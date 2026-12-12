"""统一底层模型注册表与本机缓存解析。

全套工具（纪录片译制 wally-dubbing、WallyTS 会议纪要、通用 ASR 技能）共享同一套
本机已缓存的 Apple Silicon 语音模型底座，避免重复下载多套权重或触发 HuggingFace 门禁：
1. ASR 主模型：aufklarer/Qwen3-ASR-0.6B-MLX-4bit（兼备 SenseVoice / Whisper 离线回退）
2. 词级强制对齐：aufklarer/Qwen3-ForcedAligner-0.6B-4bit
3. 语音活动检测（VAD）：aufklarer/Silero-VAD-v6.2.1-MLX（兼备内置 Pyannote VAD 权重）
4. 说话人切分：aufklarer/Pyannote-Segmentation-MLX
5. 说话人声纹提取：aufklarer/WeSpeaker-ResNet34-LM-MLX
"""

from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path
from typing import Dict, Optional

HF_HUB_ROOT = Path(os.environ.get("WALLY_SPEECH_HF_HUB", os.path.expanduser("~/.cache/huggingface/hub")))
BAOCUT_CLI = Path("/Applications/BaoCut.app/Contents/MacOS/baocut-cli")
COLI_BIN = Path(shutil.which("coli") or "/opt/homebrew/bin/coli")
FFMPEG_BIN = Path(shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg")

UNIFIED_MODEL_SPECS = {
    "asr": {
        "id": "qwen3-asr-0.6b",
        "repo": "aufklarer/Qwen3-ASR-0.6B-MLX-4bit",
        "hub_dir": "models--aufklarer--Qwen3-ASR-0.6B-MLX-4bit",
        "required": ["config.json", "model.safetensors", "vocab.json"],
        "role": "中英双语主语音识别（MLX 4-bit）",
    },
    "aligner": {
        "id": "qwen3-forced-aligner-0.6b",
        "repo": "aufklarer/Qwen3-ForcedAligner-0.6B-4bit",
        "hub_dir": "models--aufklarer--Qwen3-ForcedAligner-0.6B-4bit",
        "required": ["config.json", "model.safetensors", "vocab.json"],
        "role": "中英与数字毫秒级强制对齐（替代 WhisperX wav2vec2）",
    },
    "vad": {
        "id": "silero-vad-v6.2.1",
        "repo": "aufklarer/Silero-VAD-v6.2.1-MLX",
        "hub_dir": "models--aufklarer--Silero-VAD-v6.2.1-MLX",
        "required": ["config.json", "model.safetensors"],
        "role": "轻量静音与语音起止检测",
    },
    "segmentation": {
        "id": "pyannote-segmentation",
        "repo": "aufklarer/Pyannote-Segmentation-MLX",
        "hub_dir": "models--aufklarer--Pyannote-Segmentation-MLX",
        "required": ["config.json", "model.safetensors"],
        "role": "多人语音局部说话人切分（免 HF Token）",
    },
    "embedding": {
        "id": "wespeaker-resnet34-lm",
        "repo": "aufklarer/WeSpeaker-ResNet34-LM-MLX",
        "hub_dir": "models--aufklarer--WeSpeaker-ResNet34-LM-MLX",
        "required": ["config.json", "model.safetensors"],
        "role": "256 维说话人声纹特征提取与聚类（MLX / PyTorch 双引擎共享同权重）",
    },
}


def resolve_snapshot(hub_dir: str, hub_root: Path = HF_HUB_ROOT) -> Optional[Path]:
    """在本地 HuggingFace 缓存中解析最新可用的 snapshot 路径。"""
    pattern = str(hub_root / hub_dir / "snapshots" / "*")
    candidates = sorted(glob.glob(pattern))
    for cand in reversed(candidates):
        p = Path(cand)
        if p.is_dir():
            return p
    return None


def metal_gpu_available() -> bool:
    """检测当前进程是否可直接访问 Apple Silicon Metal GPU。"""
    try:
        import subprocess
        import sys
        # 使用轻量独立子进程探测，避免在无 Metal 的沙箱进程中触发不可捕获初始化异常
        probe = subprocess.run(
            [sys.executable, "-c", "import mlx.core as mx; print(mx.metal.is_available())"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return probe.returncode == 0 and "True" in probe.stdout
    except Exception:
        return False


def check_environment(hub_root: Path = HF_HUB_ROOT) -> Dict:
    """检查统一模型栈、媒体工具与推理后端状态。"""
    models_report = {}
    all_cached = True
    for key, spec in UNIFIED_MODEL_SPECS.items():
        snap = resolve_snapshot(spec["hub_dir"], hub_root=hub_root)
        missing = []
        if snap is None:
            missing = list(spec["required"])
        else:
            for req in spec["required"]:
                if not (snap / req).exists():
                    missing.append(req)
        ready = snap is not None and len(missing) == 0
        if not ready:
            all_cached = False
        models_report[key] = {
            "id": spec["id"],
            "repo": spec["repo"],
            "role": spec["role"],
            "ready": ready,
            "snapshot": str(snap) if snap else None,
            "missing": missing,
        }

    metal_ok = metal_gpu_available()
    baocut_ok = BAOCUT_CLI.is_file()
    coli_ok = COLI_BIN.is_file()
    ffmpeg_ok = FFMPEG_BIN.is_file()

    return {
        "status": "ok" if (all_cached and ffmpeg_ok and (baocut_ok or coli_ok)) else "degraded",
        "unifiedStackReady": all_cached,
        "backends": {
            "metalGpuAccessible": metal_ok,
            "baocutCli": str(BAOCUT_CLI) if baocut_ok else None,
            "coliFallback": str(COLI_BIN) if coli_ok else None,
            "ffmpeg": str(FFMPEG_BIN) if ffmpeg_ok else None,
            "activePrimaryMode": "baocut-mlx-qwen3" if (metal_ok and baocut_ok) else "shared-weights-cpu-hybrid",
        },
        "models": models_report,
    }
