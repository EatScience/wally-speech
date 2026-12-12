"""统一转写、热词纠偏、说话人分离与格式化流水线。

引擎调度优先级（使用同一套底层模型资产）：
1. 若本机 Apple Silicon Metal GPU 可直连且 BaoCut CLI 可用：
   直接调用 BaoCut 原生推理内核（`qwen3-asr-0.6b` + `Qwen3-ForcedAligner-0.6B-4bit` +
   `Silero-VAD` + `Pyannote-Segmentation` + `WeSpeaker-ResNet34-LM`），最快且精度最高。
2. 若在无 GPU 沙箱/后台轻量模式运行：
   使用 `coli asr -j --model sensevoice`（按静音智能切段，杜绝 30s 硬切腰斩词语）获取逐字时间戳，
   再直接运行同一份 `WeSpeaker-ResNet34-LM-MLX` 声纹权重 + WhisperX `IntervalTree` 词级角色分配。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .align_dub import (
    audit_spoken_vs_asr,
    detect_speech_bounds,
    project_word_clock_to_display,
    split_cues_preserving_numbers,
)
from .audio import SAMPLE_RATE, ensure_standard_wav16k, load_wav16k_float32
from .diarize import assign_speakers_to_words, detect_speech_windows, diarize_waveform
from .models import BAOCUT_CLI, COLI_BIN, metal_gpu_available

DEFAULT_HOTWORDS_PATH = Path(__file__).resolve().parents[2] / "config" / "hotwords.json"


def load_hotword_map(hotwords_path: Optional[Path] = None) -> Dict[str, str]:
    """加载术语/专有名词纠偏映射表（错词变体 -> 标准写法）。"""
    path = Path(hotwords_path) if hotwords_path else DEFAULT_HOTWORDS_PATH
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    mapping: Dict[str, str] = {}
    for canonical, variants in raw.get("terms", {}).items():
        for v in variants:
            if v and v != canonical:
                mapping[v] = canonical
    return mapping


def apply_hotword_corrections(text: str, mapping: Dict[str, str]) -> str:
    """在不破坏上下文数字与标点的前提下，修正高频中英混杂专有名词误识别。"""
    if not text or not mapping:
        return text
    result = text
    # 按变体长度降序替换，优先匹配长词组（如 `final cash` -> `Final Cut`）
    for variant in sorted(mapping.keys(), key=len, reverse=True):
        canonical = mapping[variant]
        if variant.isascii() and variant.replace(" ", "").isalpha():
            pattern = re.compile(r"(?<![A-Za-z])" + re.escape(variant) + r"(?![A-Za-z])", re.IGNORECASE)
            result = pattern.sub(canonical, result)
        else:
            result = result.replace(variant, canonical)
    # 清理 SenseVoice 偶发连出的 `。，` 双标点
    result = result.replace("。，", "。").replace("，。", "。")
    return result


def _smart_vad_chunks(waveform: np.ndarray, max_chunk_sec: float = 25.0) -> List[Tuple[float, float]]:
    """按自然静音停顿合并语音块（每块 ≤25s），彻底修复 WallyTS 旧版固定 30s 切破词尾的问题。"""
    wins = detect_speech_windows(waveform, min_speech_sec=0.2, min_silence_sec=0.35, max_window_sec=8.0, window_hop_sec=8.0)
    if not wins:
        total = round(len(waveform) / float(SAMPLE_RATE), 3)
        return [(0.0, total)] if total > 0 else []

    merged: List[Tuple[float, float]] = []
    cur_s, cur_e = wins[0]
    for s, e in wins[1:]:
        if (e - cur_s) <= max_chunk_sec and (s - cur_e) <= 1.5:
            cur_e = e
        else:
            merged.append((round(cur_s, 3), round(cur_e, 3)))
            cur_s, cur_e = s, e
    merged.append((round(cur_s, 3), round(cur_e, 3)))
    return merged


def _transcribe_via_baocut_mlx(wav_path: Path, speakers: Optional[int] = None) -> Optional[Dict]:
    """在桌面有 Metal 权限时调用 BaoCut 原生 Qwen3-ASR + Qwen3-ForcedAligner + WeSpeaker-MLX。"""
    if not BAOCUT_CLI.is_file() or not metal_gpu_available():
        return None
    tmp_proj = Path(tempfile.mkdtemp(prefix="wally-bcut-")) / "run.bcut"
    try:
        cmd = [
            str(BAOCUT_CLI),
            "--json",
            "transcribe",
            str(wav_path),
            "--model",
            "qwen3-asr-0.6b",
            "--offline",
            "--project",
            str(tmp_proj),
        ]
        if speakers is not None and speakers >= 1:
            cmd += ["--speakers", str(speakers)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if proc.returncode != 0:
            return None
        transcript_file = tmp_proj / "transcript.json"
        if not transcript_file.is_file():
            return None
        doc = json.loads(transcript_file.read_text(encoding="utf-8"))
        words_raw = doc.get("words") or []
        words = []
        for w in words_raw:
            txt = w.get("text") or w.get("word") or ""
            s = w.get("start", w.get("s"))
            e = w.get("end", w.get("e", s))
            sp = w.get("sp") or w.get("speaker")
            if txt and s is not None:
                entry = {"word": txt, "start": round(float(s), 3), "end": round(float(e), 3)}
                if sp:
                    entry["speaker"] = str(sp)
                words.append(entry)
        if not words:
            return None
        return {"backend": "baocut-qwen3-mlx", "words": words}
    except Exception:
        return None
    finally:
        if tmp_proj.parent.exists():
            shutil.rmtree(tmp_proj.parent, ignore_errors=True)


def _transcribe_via_coli_sensevoice(wav_path: Path, waveform: np.ndarray) -> Dict:
    """按自然停顿分块调用 SenseVoice 获取逐 token 起止时间戳（兼容无 Metal 环境与高速初稿）。"""
    if not COLI_BIN.is_file():
        raise RuntimeError(f"未找到 coli 命令：{COLI_BIN}")
    chunks = _smart_vad_chunks(waveform, max_chunk_sec=25.0)
    all_words: List[Dict] = []

    with tempfile.TemporaryDirectory(prefix="wally-sv-") as tmpdir:
        tmp_dir_p = Path(tmpdir)
        for idx, (c_start, c_end) in enumerate(chunks):
            i0 = max(0, int(c_start * SAMPLE_RATE))
            i1 = min(len(waveform), int(c_end * SAMPLE_RATE) + int(0.15 * SAMPLE_RATE))
            pcm_i16 = np.clip(waveform[i0:i1] * 32768.0, -32768, 32767).astype("<i2")
            chunk_wav = tmp_dir_p / f"chunk_{idx:04d}.wav"
            with wave.open(str(chunk_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(pcm_i16.tobytes())

            proc = subprocess.run(
                [str(COLI_BIN), "asr", "-j", "--model", "sensevoice", str(chunk_wav)],
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )
            payload = json.loads(proc.stdout)
            tokens = payload.get("tokens") or []
            ts_list = payload.get("timestamps") or []
            for ti, tok in enumerate(tokens):
                rel_s = float(ts_list[ti]) if ti < len(ts_list) else 0.0
                if ti + 1 < len(ts_list):
                    rel_e = max(rel_s + 0.04, min(float(ts_list[ti + 1]), rel_s + 0.45))
                else:
                    rel_e = min(c_end - c_start, rel_s + 0.18)
                all_words.append({
                    "word": tok,
                    "start": round(c_start + rel_s, 3),
                    "end": round(c_start + rel_e, 3),
                })

    return {"backend": "sensevoice+wespeaker-shared", "words": all_words}


def group_words_into_turns(
    words: List[Dict],
    hotword_map: Dict[str, str],
    speaker_labels: Optional[Dict[str, str]] = None,
    max_pause_sec: float = 1.8,
) -> List[Dict]:
    """将带说话人标签的逐字词流聚合为结构化对话轮次（Turns），并对每段应用热词纠偏。"""
    if not words:
        return []

    label_map = speaker_labels or {}

    def display_spk(spk_id: Optional[str]) -> str:
        if not spk_id:
            return "说话人 1"
        if spk_id in label_map:
            return label_map[spk_id]
        m = re.match(r"^s(\d+)$", spk_id)
        return f"说话人 {m.group(1)}" if m else spk_id

    turns: List[Dict] = []
    cur_words: List[Dict] = []
    cur_spk = words[0].get("speaker", "s1")

    def flush():
        nonlocal cur_words
        if not cur_words:
            return
        parts: List[str] = []
        for w in cur_words:
            tk = w["word"]
            if parts and parts[-1][-1:].isascii() and parts[-1][-1:].isalnum() and tk[:1].isascii() and tk[:1].isalnum():
                parts.append(tk)
            else:
                parts.append(tk)
        raw_text = "".join(parts).strip().lstrip("，。！？；：、,.!?;:")
        clean_text = apply_hotword_corrections(raw_text, hotword_map)
        if clean_text:
            turns.append({
                "speakerId": cur_spk or "s1",
                "speaker": display_spk(cur_spk),
                "start": cur_words[0]["start"],
                "end": cur_words[-1]["end"],
                "text": clean_text,
            })
        cur_words = []

    punct_chars = set("，。！？；：,.!?;:")
    for idx_w, w in enumerate(words):
        w_spk = w.get("speaker", cur_spk)
        gap = (w["start"] - cur_words[-1]["end"]) if cur_words else 0.0
        if cur_words and w_spk != cur_spk:
            # 若上一个字符不是标点且间隔极短（<0.18s），而接下来 1~2 个字符内紧跟标点，先将该词尾吸收入当前句再换人
            last_tk = cur_words[-1]["word"]
            near_punct = any(words[k]["word"] in punct_chars for k in range(idx_w, min(len(words), idx_w + 3)))
            if last_tk not in punct_chars and gap < 0.18 and near_punct:
                cur_words.append(w)
                if w["word"] in punct_chars:
                    flush()
                    if idx_w + 1 < len(words):
                        cur_spk = words[idx_w + 1].get("speaker", w_spk)
                continue
            flush()
            cur_spk = w_spk
        elif cur_words and (gap > max_pause_sec and len(cur_words) >= 12):
            flush()
            cur_spk = w_spk
        cur_words.append(w)
    flush()

    # 合并因极短语气词（如单字“嗯”“啊”）在长独白中被误切出的 <0.8s 孤立夹心轮次
    smoothed: List[Dict] = []
    for idx, t in enumerate(turns):
        if (
            smoothed
            and idx + 1 < len(turns)
            and smoothed[-1]["speakerId"] == turns[idx + 1]["speakerId"]
            and t["speakerId"] != smoothed[-1]["speakerId"]
            and (t["end"] - t["start"]) < 0.8
            and len(t["text"]) <= 2
        ):
            smoothed[-1]["end"] = t["end"]
            smoothed[-1]["text"] += t["text"]
            continue
        if smoothed and smoothed[-1]["speakerId"] == t["speakerId"] and (t["start"] - smoothed[-1]["end"]) <= 2.2:
            sep = "" if smoothed[-1]["text"][-1:] in "，。！？；：,.!?;" else "，"
            smoothed[-1]["end"] = t["end"]
            smoothed[-1]["text"] = apply_hotword_corrections(smoothed[-1]["text"] + sep + t["text"], hotword_map)
        else:
            smoothed.append(t)
    return smoothed


def format_timestamp_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def render_markdown_transcript(result: Dict, title: Optional[str] = None) -> str:
    """渲染适合 WallyTS 会议复盘及纪要提取 quote 的分角色时间轴 Markdown。"""
    heading = title or Path(result["source"]).stem
    lines = [f"# {heading}", ""]
    turns = result.get("turns") or []
    speaker_count = len({t["speakerId"] for t in turns})
    for t in turns:
        ts = format_timestamp_mmss(t["start"])
        if speaker_count > 1 or result.get("diarizationEnabled", True):
            lines.append(f"[{ts}] **{t['speaker']}**：{t['text']}")
        else:
            lines.append(f"[{ts}] {t['text']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_wallyts_plain_text(result: Dict) -> str:
    """渲染可直接返回给 WallyTS `transcribe_bytes` 写入 `transcript.md` 正文的纯文本段落。"""
    turns = result.get("turns") or []
    speaker_count = len({t["speakerId"] for t in turns})
    lines = []
    for t in turns:
        ts = format_timestamp_mmss(t["start"])
        if speaker_count > 1:
            lines.append(f"[{ts}] {t['speaker']}：{t['text']}")
        else:
            lines.append(f"[{ts}] {t['text']}")
    return "\n\n".join(lines)


def render_srt(cues: List[Dict]) -> str:
    blocks = []
    for idx, c in enumerate(cues, start=1):
        blocks.append(f"{idx}\n{format_srt_time(c['start'])} --> {format_srt_time(c['end'])}\n{c['text']}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def transcribe_pipeline(
    input_path: Path,
    num_speakers: Optional[int] = None,
    enable_diarization: bool = True,
    hotwords_path: Optional[Path] = None,
    speaker_labels: Optional[Dict[str, str]] = None,
    start_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
) -> Dict:
    """统一语音转写 + 声纹角色分离 + 词级时间归属主流程。"""
    input_path = Path(input_path).resolve()
    hotword_map = load_hotword_map(hotwords_path)

    with tempfile.TemporaryDirectory(prefix="wally-pipe-") as tmpdir:
        wav_path, duration = ensure_standard_wav16k(
            input_path,
            Path(tmpdir) / "norm16k.wav",
            start_sec=start_sec,
            duration_sec=duration_sec,
        )
        waveform = load_wav16k_float32(wav_path)

        asr_out = _transcribe_via_baocut_mlx(wav_path, speakers=num_speakers if enable_diarization else 0)
        if asr_out is None:
            asr_out = _transcribe_via_coli_sensevoice(wav_path, waveform)

        words = asr_out["words"]
        has_native_spk = any("speaker" in w for w in words)

        diar_turns: List[Tuple[float, float, str]] = []
        if enable_diarization and not has_native_spk and len(words) > 0:
            diar_turns = diarize_waveform(waveform, num_speakers=num_speakers)
            words = assign_speakers_to_words(diar_turns, words, fill_nearest=True)
        elif not enable_diarization:
            for w in words:
                w["speaker"] = "s1"

        turns = group_words_into_turns(words, hotword_map=hotword_map, speaker_labels=speaker_labels)
        speakers_detected = sorted({t["speakerId"] for t in turns})

        return {
            "status": "ok",
            "source": str(input_path),
            "durationSec": duration,
            "backend": asr_out["backend"],
            "diarizationEnabled": enable_diarization,
            "speakerCount": len(speakers_detected),
            "speakers": speakers_detected,
            "turnCount": len(turns),
            "turns": turns,
            "words": words,
        }


def align_and_audit_dub_segment(
    audio_path: Path,
    spoken_text: str,
    display_text: Optional[str] = None,
    max_cue_units: int = 25,
    strip_clause_punct: bool = False,
    hotwords_path: Optional[Path] = None,
) -> Dict:
    """对单条纪录片配音 WAV 执行统一强制重定时与同音容错质检。"""
    audio_path = Path(audio_path).resolve()
    disp = display_text if display_text is not None else spoken_text
    hotword_map = load_hotword_map(hotwords_path)

    with tempfile.TemporaryDirectory(prefix="wally-dub-") as tmpdir:
        wav_path, duration = ensure_standard_wav16k(audio_path, Path(tmpdir) / "dub16k.wav")
        waveform = load_wav16k_float32(wav_path)
        speech_onset, speech_offset = detect_speech_bounds(waveform)

        asr_out = _transcribe_via_baocut_mlx(wav_path, speakers=0)
        if asr_out is None:
            asr_out = _transcribe_via_coli_sensevoice(wav_path, waveform)

        words = asr_out["words"]
        rec_raw = "".join(w["word"] for w in words)
        rec_fixed = apply_hotword_corrections(rec_raw, hotword_map)

        qa = audit_spoken_vs_asr(spoken_text, rec_fixed)
        timed_tokens = project_word_clock_to_display(disp, words, speech_onset, speech_offset)
        cues = split_cues_preserving_numbers(
            timed_tokens,
            max_units=max_cue_units,
            strip_clause_punct=strip_clause_punct,
        )

        return {
            "status": "ok",
            "audio": str(audio_path),
            "durationSec": duration,
            "speechBounds": {"start": speech_onset, "end": speech_offset},
            "backend": asr_out["backend"],
            "spokenText": spoken_text,
            "displayText": disp,
            "recognizedText": rec_fixed,
            "qa": qa,
            "cues": cues,
            "timedTokens": timed_tokens,
        }
