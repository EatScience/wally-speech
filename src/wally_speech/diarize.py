"""统一声纹分离与 WhisperX IntervalTree 词级说话人归属引擎。

直接复用本机已缓存的免门禁 `aufklarer/WeSpeaker-ResNet34-LM-MLX/model.safetensors` 权重
与本地语音段检测，对语音片段提取 256 维归一化声纹，经余弦凝聚层次聚类后，使用 O(log N)
区间树（IntervalTree）把每个词/字精确分配给对应说话人。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from safetensors import safe_open
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from .audio import SAMPLE_RATE
from .models import UNIFIED_MODEL_SPECS, resolve_snapshot


class IntervalTree:
    """移植自 WhisperX 的 O(log N) 区间树，用于高速计算字/词与说话人时间段的交集时长。"""

    def __init__(self, intervals: List[Tuple[float, float, str]]):
        if not intervals:
            self.starts = np.array([], dtype=np.float64)
            self.ends = np.array([], dtype=np.float64)
            self.speakers: List[str] = []
            return
        ordered = sorted(intervals, key=lambda x: x[0])
        self.starts = np.array([i[0] for i in ordered], dtype=np.float64)
        self.ends = np.array([i[1] for i in ordered], dtype=np.float64)
        self.speakers = [i[2] for i in ordered]

    def query(self, start: float, end: float) -> List[Tuple[str, float]]:
        if len(self.starts) == 0:
            return []
        probe_end = max(end, start + 1e-3)
        right_idx = int(np.searchsorted(self.starts, probe_end, side="left"))
        if right_idx == 0:
            return []
        overlaps = (self.starts[:right_idx] < probe_end) & (self.ends[:right_idx] > start)
        hits: List[Tuple[str, float]] = []
        for idx in np.where(overlaps)[0]:
            inter = min(float(self.ends[idx]), probe_end) - max(float(self.starts[idx]), start)
            if inter > 0:
                hits.append((self.speakers[idx], inter))
        return hits

    def find_nearest(self, midpoint: float) -> Optional[str]:
        if len(self.starts) == 0:
            return None
        mids = (self.starts + self.ends) * 0.5
        nearest_idx = int(np.argmin(np.abs(mids - midpoint)))
        return self.speakers[nearest_idx]


class _BasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.shortcut = (
            nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=True)
            if (stride != 1 or in_planes != planes)
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        res = self.shortcut(x) if self.shortcut is not None else x
        return F.relu(out + res)


class SharedWeSpeakerResNet34(nn.Module):
    """直接加载本机 `aufklarer/WeSpeaker-ResNet34-LM-MLX/model.safetensors` 74 层预融合权重。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=True)
        self.layer1 = self._make_layer(32, 32, 3, stride=1)
        self.layer2 = self._make_layer(32, 64, 4, stride=2)
        self.layer3 = self._make_layer(64, 128, 6, stride=2)
        self.layer4 = self._make_layer(128, 256, 3, stride=2)
        self.embedding = nn.Linear(5120, 256, bias=True)

    @staticmethod
    def _make_layer(in_p: int, out_p: int, blocks: int, stride: int) -> nn.ModuleList:
        strides = [stride] + [1] * (blocks - 1)
        items = []
        cur = in_p
        for s in strides:
            items.append(_BasicBlock(cur, out_p, s))
            cur = out_p
        return nn.ModuleList(items)

    def forward(self, fbank: torch.Tensor) -> torch.Tensor:
        # WeSpeaker 标准布局：(B, T, F=80) -> (B, 1, F=80, T)
        x = fbank.transpose(1, 2).unsqueeze(1)
        x = F.relu(self.conv1(x))
        for group in (self.layer1, self.layer2, self.layer3, self.layer4):
            for blk in group:
                x = blk(x)
        # TSTP 统计池化：(B, 256, 10, T_out) -> (B, 2560, T_out) -> 均值 + 标准差 = 5120
        x = x.reshape(x.size(0), -1, x.size(-1))
        mean = x.mean(dim=-1)
        std = torch.sqrt(x.var(dim=-1, unbiased=False) + 1e-7)
        stat = torch.cat([mean, std], dim=-1)
        return F.normalize(self.embedding(stat), p=2, dim=-1)


_CACHED_WESPEAKER: Optional[SharedWeSpeakerResNet34] = None


def load_shared_wespeaker() -> SharedWeSpeakerResNet34:
    """单例加载统一底座中的 WeSpeaker-ResNet34-LM 声纹模型。"""
    global _CACHED_WESPEAKER
    if _CACHED_WESPEAKER is not None:
        return _CACHED_WESPEAKER

    snap = resolve_snapshot(UNIFIED_MODEL_SPECS["embedding"]["hub_dir"])
    if snap is None:
        raise FileNotFoundError("未找到本机缓存的 aufklarer/WeSpeaker-ResNet34-LM-MLX 模型。")
    st_path = snap / "model.safetensors"
    model = SharedWeSpeakerResNet34().eval()
    state = {}
    with safe_open(str(st_path), framework="pt") as handle:
        for key in handle.keys():
            tensor = handle.get_tensor(key)
            if tensor.ndim == 4:
                # MLX OHWI -> PyTorch OIHW
                tensor = tensor.permute(0, 3, 1, 2).contiguous()
            state[key] = tensor
    model.load_state_dict(state, strict=True)
    _CACHED_WESPEAKER = model
    return model


def detect_speech_windows(
    waveform: np.ndarray,
    min_speech_sec: float = 0.35,
    min_silence_sec: float = 0.35,
    max_window_sec: float = 3.2,
    window_hop_sec: float = 1.6,
) -> List[Tuple[float, float]]:
    """检测有声区间并切分为适合提取纯单人声纹的短窗口（默认 1.6~3.2s）。"""
    frame_len = int(0.02 * SAMPLE_RATE)  # 20ms
    if len(waveform) < frame_len:
        return []
    n_frames = len(waveform) // frame_len
    frames = waveform[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    noise_floor = float(np.percentile(rms, 15))
    thresh = max(0.006, min(0.035, noise_floor * 2.8))
    active = rms >= thresh

    # 填平短于 min_silence_sec 的句内微停顿
    max_gap_frames = max(1, int(round(min_silence_sec / 0.02)))
    min_speech_frames = max(1, int(round(min_speech_sec / 0.02)))

    raw_regions: List[Tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if not active[i]:
            i += 1
            continue
        j = i + 1
        while j < n_frames and active[j]:
            j += 1
        if raw_regions and (i - raw_regions[-1][1]) <= max_gap_frames:
            raw_regions[-1] = (raw_regions[-1][0], j)
        else:
            raw_regions.append((i, j))
        i = j

    windows: List[Tuple[float, float]] = []
    for s_f, e_f in raw_regions:
        if (e_f - s_f) < min_speech_frames:
            continue
        reg_start = s_f * 0.02
        reg_end = e_f * 0.02
        reg_dur = reg_end - reg_start
        if reg_dur <= max_window_sec:
            windows.append((round(reg_start, 3), round(reg_end, 3)))
        else:
            cur = reg_start
            while cur + min_speech_sec < reg_end:
                w_end = min(cur + max_window_sec, reg_end)
                if reg_end - w_end < 0.6:
                    w_end = reg_end
                windows.append((round(cur, 3), round(w_end, 3)))
                if w_end >= reg_end:
                    break
                cur += window_hop_sec
    return windows


def extract_embeddings(waveform: np.ndarray, windows: List[Tuple[float, float]]) -> np.ndarray:
    """对一系列语音窗口提取 256 维 L2 归一化 WeSpeaker 声纹特征。"""
    if not windows:
        return np.zeros((0, 256), dtype=np.float32)
    model = load_shared_wespeaker()
    embs: List[np.ndarray] = []
    with torch.inference_mode():
        for start_s, end_s in windows:
            i0 = max(0, int(start_s * SAMPLE_RATE))
            i1 = min(len(waveform), int(end_s * SAMPLE_RATE))
            clip = waveform[i0:i1]
            if len(clip) < int(0.4 * SAMPLE_RATE):
                clip = np.pad(clip, (0, int(0.4 * SAMPLE_RATE) - len(clip)))
            wav_t = torch.from_numpy(clip).unsqueeze(0) * 32768.0
            fb = torchaudio.compliance.kaldi.fbank(
                wav_t,
                num_mel_bins=80,
                sample_frequency=SAMPLE_RATE,
                frame_length=25.0,
                frame_shift=10.0,
                dither=0.0,
                window_type="hamming",
            )
            fb = fb - fb.mean(dim=0, keepdim=True)
            vec = model(fb.unsqueeze(0))[0].cpu().numpy()
            embs.append(vec)
    return np.vstack(embs)


def cluster_speakers(
    windows: List[Tuple[float, float]],
    embeddings: np.ndarray,
    num_speakers: Optional[int] = None,
    min_speakers: int = 1,
    max_speakers: int = 8,
    distance_threshold: float = 0.52,
    min_speaker_total_sec: float = 1.5,
) -> List[Tuple[float, float, str]]:
    """余弦距离凝聚聚类 + 短碎簇折叠 + 相邻同人平滑合并。"""
    n = len(windows)
    if n == 0:
        return []
    if n == 1 or (num_speakers == 1):
        return [(windows[0][0], windows[0][1], "s1")] if n == 1 else [(s, e, "s1") for s, e in windows]

    # 余弦距离矩阵（1 - cosine_similarity），裁剪至非负避免浮点误差
    dists = np.clip(pdist(embeddings, metric="cosine"), 0.0, 2.0)
    Z = linkage(dists, method="average")

    if num_speakers is not None and num_speakers >= 2:
        raw_labels = fcluster(Z, t=min(num_speakers, n), criterion="maxclust")
    else:
        raw_labels = fcluster(Z, t=distance_threshold, criterion="distance")
        unique_cnt = len(set(raw_labels))
        if unique_cnt < min_speakers and n >= min_speakers:
            raw_labels = fcluster(Z, t=min_speakers, criterion="maxclust")
        elif unique_cnt > max_speakers:
            raw_labels = fcluster(Z, t=max_speakers, criterion="maxclust")

    # 统计各簇总发言时长，把极短噪声簇并入质心最近的主说话人
    durations: Dict[int, float] = {}
    centroids: Dict[int, np.ndarray] = {}
    for idx, cid in enumerate(raw_labels):
        cid = int(cid)
        dur = windows[idx][1] - windows[idx][0]
        durations[cid] = durations.get(cid, 0.0) + dur
    for cid in set(int(x) for x in raw_labels):
        mask = np.array([int(x) == cid for x in raw_labels])
        c_vec = embeddings[mask].mean(axis=0)
        norm = np.linalg.norm(c_vec) + 1e-9
        centroids[cid] = c_vec / norm

    major_cids = [c for c, d in durations.items() if d >= min_speaker_total_sec]
    if not major_cids:
        major_cids = [max(durations.items(), key=lambda kv: kv[1])[0]]

    remapped_cids: List[int] = []
    for cid in (int(x) for x in raw_labels):
        if cid in major_cids:
            remapped_cids.append(cid)
        else:
            best = max(major_cids, key=lambda m: float(np.dot(centroids[cid], centroids[m])))
            remapped_cids.append(best)

    # 按首次出场顺序稳定编号 s1, s2, ...
    order_map: Dict[int, str] = {}
    diarized: List[Tuple[float, float, str]] = []
    for (s, e), cid in zip(windows, remapped_cids):
        if cid not in order_map:
            order_map[cid] = f"s{len(order_map) + 1}"
        spk = order_map[cid]
        if diarized and diarized[-1][2] == spk and (s - diarized[-1][1]) <= 0.8:
            diarized[-1] = (diarized[-1][0], max(diarized[-1][1], e), spk)
        else:
            diarized.append((s, e, spk))

    return diarized


def diarize_waveform(
    waveform: np.ndarray,
    num_speakers: Optional[int] = None,
    min_speakers: int = 1,
    max_speakers: int = 8,
    distance_threshold: float = 0.52,
) -> List[Tuple[float, float, str]]:
    """端到端声纹切分与聚类，返回 [(start, end, 's1'), ...]。"""
    windows = detect_speech_windows(waveform)
    if not windows:
        return []
    embs = extract_embeddings(waveform, windows)
    return cluster_speakers(
        windows,
        embs,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        distance_threshold=distance_threshold,
    )


def assign_speakers_to_words(
    diarization_turns: List[Tuple[float, float, str]],
    words: List[Dict],
    fill_nearest: bool = True,
) -> List[Dict]:
    """使用 WhisperX IntervalTree 为每个词/字分配说话人标签。"""
    if not words or not diarization_turns:
        return words
    tree = IntervalTree(diarization_turns)
    enriched = []
    for w in words:
        item = dict(w)
        ws = item.get("start")
        we = item.get("end", ws)
        if ws is not None:
            if we is None or we <= ws:
                we = ws + 0.08
            overlaps = tree.query(float(ws), float(we))
            if overlaps:
                scores: Dict[str, float] = {}
                for spk, dur in overlaps:
                    scores[spk] = scores.get(spk, 0.0) + dur
                item["speaker"] = max(scores.items(), key=lambda kv: kv[1])[0]
            elif fill_nearest:
                nearest = tree.find_nearest((float(ws) + float(we)) * 0.5)
                if nearest:
                    item["speaker"] = nearest
        enriched.append(item)
    return enriched
