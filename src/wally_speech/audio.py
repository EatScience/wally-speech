"""通用音频解码与安克录音豆（Anker Soundcore）160 字节裸 Opus 帧无损封装。"""

from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Tuple

import numpy as np

from .models import FFMPEG_BIN

SAMPLE_RATE = 16000
ANKER_OPUS_FRAME_BYTES = 160
ANKER_SAMPLES_PER_FRAME_48K = 960


def _ogg_crc(data: bytes) -> int:
    """计算标准 Ogg 页 CRC-32（多项式 0x04C11DB7，无反转）。"""
    crc = 0
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            if crc & 0x80000000:
                crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFFFF
    return crc


def _ogg_page(packets: list[bytes], sequence: int, granule: int, flags: int) -> bytes:
    segments = bytearray()
    for pkt in packets:
        n = len(pkt)
        while n >= 255:
            segments.append(255)
            n -= 255
        segments.append(n)

    page = bytearray()
    page.extend(b"OggS")
    page.append(0)
    page.append(flags)
    page.extend(granule.to_bytes(8, "little", signed=False))
    page.extend((0x41524B52).to_bytes(4, "little", signed=False))  # 'ARKR'
    page.extend(sequence.to_bytes(4, "little", signed=False))
    page.extend(b"\x00\x00\x00\x00")
    page.append(len(segments))
    page.extend(segments)
    for pkt in packets:
        page.extend(pkt)

    crc = _ogg_crc(bytes(page))
    page[22:26] = crc.to_bytes(4, "little", signed=False)
    return bytes(page)


def is_raw_anker_opus(path: Path) -> bool:
    """判断是否为安克录音豆导出的 160 字节定长裸 Opus 帧文件。"""
    if not path.is_file():
        return False
    head = path.read_bytes()[:16] if path.stat().st_size >= 16 else b""
    if len(head) < 4:
        return False
    if head.startswith((b"OggS", b"RIFF", b"ID3", b"fLaC")) or head[4:8] == b"ftyp":
        return False
    # 录音豆 .opus 文件大小通常是 160 字节整数倍，且首字节为 Opus TOC（常见 0xbc / 0xb8 / 0xf8 等）
    return path.suffix.lower() == ".opus" and (path.stat().st_size % ANKER_OPUS_FRAME_BYTES == 0 or head[0] in (0xBC, 0xB8, 0xF8, 0x78))


def mux_anker_raw_opus_to_ogg(raw_bytes: bytes) -> bytes:
    """将安克录音豆 160 字节裸 Opus 帧封装为标准 Ogg Opus 字节流，供 ffmpeg 直接解码。"""
    head = bytearray(b"OpusHead")
    head.extend(bytes([1, 1]))  # version 1, mono
    head.extend((3840).to_bytes(2, "little"))
    head.extend((48000).to_bytes(4, "little"))
    head.extend(bytes([0, 0, 0]))

    tags = bytearray(b"OpusTags")
    tags.extend((13).to_bytes(4, "little"))
    tags.extend(b"AnkerRecorder")
    tags.extend((0).to_bytes(4, "little"))

    out = bytearray()
    out.extend(_ogg_page([bytes(head)], 0, 0, 0x02))
    out.extend(_ogg_page([bytes(tags)], 1, 0, 0x00))

    frames: list[bytes] = []
    for offset in range(0, len(raw_bytes), ANKER_OPUS_FRAME_BYTES):
        chunk = raw_bytes[offset : offset + ANKER_OPUS_FRAME_BYTES]
        if len(chunk) < ANKER_OPUS_FRAME_BYTES:
            break
        trimmed = chunk.rstrip(b"\x00")
        frames.append(trimmed if trimmed else chunk[:1])

    total_batches = (len(frames) + 49) // 50
    granule = 0
    for idx in range(total_batches):
        batch = frames[idx * 50 : (idx + 1) * 50]
        granule += ANKER_SAMPLES_PER_FRAME_48K * len(batch)
        flags = 0x04 if (idx + 1 == total_batches) else 0x00
        out.extend(_ogg_page(batch, 2 + idx, granule, flags))
    return bytes(out)


def ensure_standard_wav16k(
    input_path: Path,
    out_wav_path: Path,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> Tuple[Path, float]:
    """将任意媒体文件（含录音豆裸 .opus）转换为 16kHz 单声道 16-bit WAV 并返回时长（秒）。"""
    input_path = Path(input_path)
    out_wav_path = Path(out_wav_path)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)

    temp_ogg = None
    try:
        src_for_ffmpeg = input_path
        if is_raw_anker_opus(input_path):
            raw_bytes = input_path.read_bytes()
            if start_sec is not None or duration_sec is not None:
                s_frame = int((start_sec or 0.0) * 50)
                n_frames = int(duration_sec * 50) if duration_sec is not None else None
                s_byte = s_frame * ANKER_OPUS_FRAME_BYTES
                e_byte = (s_frame + n_frames) * ANKER_OPUS_FRAME_BYTES if n_frames is not None else len(raw_bytes)
                raw_bytes = raw_bytes[s_byte:e_byte]
                start_sec = None
                duration_sec = None
            ogg_bytes = mux_anker_raw_opus_to_ogg(raw_bytes)
            fd, tmp_name = tempfile.mkstemp(suffix=".ogg", prefix="wally-opus-")
            with open(fd, "wb") as handle:
                handle.write(ogg_bytes)
            temp_ogg = Path(tmp_name)
            src_for_ffmpeg = temp_ogg

        cmd = [str(FFMPEG_BIN), "-nostdin", "-y", "-loglevel", "error"]
        if start_sec is not None and start_sec > 0:
            cmd += ["-ss", f"{start_sec:.3f}"]
        cmd += ["-i", str(src_for_ffmpeg)]
        if duration_sec is not None and duration_sec > 0:
            cmd += ["-t", f"{duration_sec:.3f}"]
        cmd += ["-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(out_wav_path)]
        subprocess.run(cmd, check=True)
    finally:
        if temp_ogg and temp_ogg.exists():
            temp_ogg.unlink(missing_ok=True)

    with wave.open(str(out_wav_path), "rb") as wf:
        duration = wf.getnframes() / float(wf.getframerate())
    return out_wav_path, round(duration, 3)


def load_wav16k_float32(wav_path: Path) -> np.ndarray:
    """读取 16kHz 单声道 16-bit WAV 为 [-1.0, 1.0] float32 数组。"""
    with wave.open(str(wav_path), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0
