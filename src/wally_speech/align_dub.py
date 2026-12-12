"""纪录片译制专用：配音稿→正规字幕原稿强制重定时（保护数字/百分比）与同音容错质检。

解决 `wally-dubbing` 在《健康真相》与 *The Game Changers* 中总结的两大核心痛点：
1. 字幕原稿（如 `112.2 英里`、`5%–10%`）与配音专用稿（`一百一十二点二英里`）字数不同，
   不能按字符位置机械复制时钟，也不能直接拿 ASR 转写当显示字幕，更不能漏句尾。
2. 自动质检后期，ASR 会将正确配音误识别为同音词（如 壶铃→狐狸、锋线→风险、犬齿→全齿），
   需要区分“同音疑似（phonetic_suspect，交人工快速放行）”与“真实缺词/截断（fail）”。
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .audio import SAMPLE_RATE, ensure_standard_wav16k, load_wav16k_float32

# 正规字幕中必须作为不可分割整体保护的数字/范围/单位 token
PROTECTED_DISPLAY_TOKEN_RE = re.compile(
    r"[+-]?\d+(?:\.\d+)?%?(?:\s*[–\-~～]\s*[+-]?\d+(?:\.\d+)?%?)?|[A-Za-z]+(?:['’][A-Za-z]+)?|[\u4e00-\u9fff]|[^\s]"
)

PUNCTUATION_SET = set("，。！？；：、,.!?;:（）()《》“”\"'—…")

# 经过实际纪录片项目验证的高频中文同音/近音等价组（用于区分真读错与 ASR 误听）
KNOWN_HOMOPHONE_GROUPS = [
    {"壶铃", "狐狸", "胡铃"},
    {"锋线", "风险", "封线"},
    {"犬齿", "全齿"},
    {"磅", "棒"},
    {"硫素", "流素", "留素"},
    {"内皮", "内皮层", "那皮"},
]

# 常见平翘舌/前后鼻音模糊声韵归一化表（轻量零依赖）
CHAR_FUZZY_KEY: Dict[str, str] = {
    "壶": "hu", "狐": "hu", "胡": "hu", "湖": "hu",
    "铃": "ling", "狸": "li", "零": "ling", "灵": "ling",
    "锋": "feng", "风": "feng", "封": "feng", "峰": "feng",
    "线": "xian", "险": "xian", "现": "xian", "限": "xian",
    "犬": "quan", "全": "quan", "权": "quan", "泉": "quan",
    "齿": "chi", "尺": "chi", "池": "chi",
    "磅": "bang", "棒": "bang", "傍": "bang",
    "硫": "liu", "流": "liu", "留": "liu",
    "素": "su", "速": "su", "宿": "su",
}


def detect_speech_bounds(waveform: np.ndarray, pad_head: float = 0.02, pad_tail: float = 0.04) -> Tuple[float, float]:
    """检测配音 WAV 真实有声首尾时刻，彻底避免 ASR 词时间戳漏掉句尾尾音。"""
    total_dur = round(len(waveform) / float(SAMPLE_RATE), 3)
    if len(waveform) == 0:
        return 0.0, 0.0
    win = int(0.01 * SAMPLE_RATE)  # 10ms 帧高精度尾音检测
    n_f = max(1, len(waveform) // win)
    frames = waveform[: n_f * win].reshape(n_f, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak < 1e-4:
        return 0.0, total_dur
    thresh = max(0.003, peak * 0.035)
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return 0.0, total_dur
    onset = max(0.0, active[0] * 0.01 - pad_head)
    offset = min(total_dur, (active[-1] + 1) * 0.01 + pad_tail)
    return round(onset, 3), round(offset, 3)


def tokenize_display_text(display_text: str) -> List[str]:
    """将正规显示字幕切分为原子单元，完整保护 `112.2`、`5%–10%`、英文词不被拆碎。"""
    return [m.group(0) for m in PROTECTED_DISPLAY_TOKEN_RE.finditer(display_text.strip())]


def _strip_punct(text: str) -> str:
    return "".join(ch for ch in text if ch not in PUNCTUATION_SET and not ch.isspace())


def project_word_clock_to_display(
    display_text: str,
    aligned_words: List[Dict],
    speech_onset: float,
    speech_offset: float,
) -> List[Dict]:
    """利用单调序列锚点（LCS 锚点 + 线性内插）把配音音频的逐词时钟安全映射回正规字幕原稿。

    即便配音稿把 `112.2 英里` 展开成 `一百一十二点二英里`（字数变多），由于前后的汉字锚点
    （如 `跑了` ... `英里`）精确对齐，`112.2` 会自动严丝合缝地获得 `一百一十二点二` 的起止时间区间，
    且句尾锚定到真实声学尾界 `speech_offset`，不漏尾音、不污染显示文字。
    """
    disp_tokens = tokenize_display_text(display_text)
    if not disp_tokens:
        return []

    valid_words = [
        w for w in aligned_words
        if w.get("word", "").strip() and w.get("start") is not None
    ]
    if not valid_words:
        step = max(0.01, (speech_offset - speech_onset) / len(disp_tokens))
        return [
            {
                "token": tok,
                "start": round(speech_onset + i * step, 3),
                "end": round(speech_onset + (i + 1) * step, 3),
            }
            for i, tok in enumerate(disp_tokens)
        ]

    # 展开 ASR/对齐词为字符级时间序列，方便与 display_tokens 寻找精确锚点
    spoken_chars: List[Tuple[str, float, float]] = []
    for idx, w in enumerate(valid_words):
        txt = _strip_punct(str(w["word"]))
        if not txt:
            continue
        ws = float(w["start"])
        we = float(w.get("end", ws + 0.08))
        if idx == len(valid_words) - 1:
            # 句尾强制延伸至真实声学尾界，消除 Whisper 漏句尾问题
            we = max(we, speech_offset)
        dur = max(0.01, we - ws)
        c_step = dur / len(txt)
        for ci, ch in enumerate(txt):
            spoken_chars.append((ch.lower(), ws + ci * c_step, ws + (ci + 1) * c_step))

    if not spoken_chars:
        return project_word_clock_to_display(display_text, [], speech_onset, speech_offset)

    spoken_seq = [c[0] for c in spoken_chars]
    disp_norm = [
        (_strip_punct(t).lower() if len(_strip_punct(t)) == 1 else f"__NUM_{i}__")
        for i, t in enumerate(disp_tokens)
    ]

    matcher = SequenceMatcher(None, disp_norm, spoken_seq, autojunk=False)
    anchors: Dict[int, Tuple[float, float]] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            di = block.a + k
            si = block.b + k
            anchors[di] = (spoken_chars[si][1], spoken_chars[si][2])

    total_n = len(disp_tokens)
    projected: List[Dict] = []
    i = 0
    while i < total_n:
        if i in anchors:
            s_t, e_t = anchors[i]
            projected.append({"token": disp_tokens[i], "start": round(s_t, 3), "end": round(e_t, 3)})
            i += 1
            continue
        # 寻找下一个锚点，把中间未直接匹配的区间（如 `112.2` 对应 `一百一十二点二`）均匀分配进去
        j = i + 1
        while j < total_n and j not in anchors:
            j += 1
        left_t = projected[-1]["end"] if projected else min(speech_onset, spoken_chars[0][1])
        right_t = anchors[j][0] if j < total_n else max(speech_offset, spoken_chars[-1][2])
        right_t = max(right_t, left_t + 0.02 * (j - i))
        span_step = (right_t - left_t) / (j - i)
        for k in range(i, j):
            offset_idx = k - i
            projected.append({
                "token": disp_tokens[k],
                "start": round(left_t + offset_idx * span_step, 3),
                "end": round(left_t + (offset_idx + 1) * span_step, 3),
            })
        i = j

    # 确保首尾覆盖完整发声区间
    projected[0]["start"] = min(projected[0]["start"], speech_onset)
    projected[-1]["end"] = max(projected[-1]["end"], speech_offset)
    return projected


def split_cues_preserving_numbers(
    timed_tokens: List[Dict],
    max_units: int = 25,
    strip_clause_punct: bool = False,
) -> List[Dict]:
    """按 BaoCut 严格上限（每条 ≤25 汉字宽度）切分字幕，保护小数点/百分号/负号/范围不泄漏。"""
    if not timed_tokens:
        return []

    def unit_weight(tok: str) -> float:
        if tok in PUNCTUATION_SET:
            return 0.0 if strip_clause_punct else 0.5
        if tok.isascii():
            return max(0.5, len(tok) * 0.5)
        return float(len(tok))

    break_puncts = {"，", "。", "！", "？", "；", "：", ",", ".", "!", "?", ";"}
    cues: List[Dict] = []
    buf: List[Dict] = []
    cur_units = 0.0

    def flush_buf():
        nonlocal buf, cur_units
        if not buf:
            return
        text_parts: List[str] = []
        for idx, item in enumerate(buf):
            tok = item["token"]
            if strip_clause_punct and tok in PUNCTUATION_SET:
                continue
            if text_parts and text_parts[-1].isascii() and tok.isascii() and tok not in PUNCTUATION_SET:
                text_parts.append(" " + tok)
            else:
                text_parts.append(tok)
        text_str = "".join(text_parts).strip()
        if text_str:
            cues.append({
                "start": buf[0]["start"],
                "end": buf[-1]["end"],
                "text": text_str,
            })
        buf = []
        cur_units = 0.0

    for item in timed_tokens:
        tok = item["token"]
        w = unit_weight(tok)
        if buf and (cur_units + w > max_units):
            flush_buf()
        buf.append(item)
        cur_units += w
        if tok in break_puncts and cur_units >= 6.0:
            flush_buf()

    flush_buf()
    return cues


def audit_spoken_vs_asr(expected_spoken: str, recognized_text: str) -> Dict:
    """对比配音目标稿与 ASR 回读结果，识别已知同音误听（phonetic_suspect），避免无效重生。"""
    exp_clean = _strip_punct(expected_spoken).lower()
    rec_clean = _strip_punct(recognized_text).lower()
    if not exp_clean:
        return {"verdict": "pass", "charSimilarity": 1.0, "notes": []}

    raw_ratio = SequenceMatcher(None, exp_clean, rec_clean, autojunk=False).ratio()
    if exp_clean == rec_clean or raw_ratio >= 0.96:
        return {"verdict": "pass", "charSimilarity": round(raw_ratio, 4), "notes": []}

    # 检查差异是否全部可由已知同音词组或近音字解释
    exp_norm = exp_clean
    rec_norm = rec_clean
    matched_homophones: List[str] = []
    for grp in KNOWN_HOMOPHONE_GROUPS:
        canonical = sorted(grp)[0]
        hit_e = any(w in exp_norm for w in grp)
        hit_r = any(w in rec_norm for w in grp)
        if hit_e and hit_r:
            for w in grp:
                exp_norm = exp_norm.replace(w, canonical)
                rec_norm = rec_norm.replace(w, canonical)
            matched_homophones.append("/".join(sorted(grp)))

    def fuzzy_seq(s: str) -> List[str]:
        return [CHAR_FUZZY_KEY.get(ch, ch) for ch in s]

    phonetic_ratio = SequenceMatcher(None, fuzzy_seq(exp_norm), fuzzy_seq(rec_norm), autojunk=False).ratio()
    len_ratio = len(rec_clean) / max(1, len(exp_clean))

    # 若字长相差过大（<0.75），判定可能是令牌截断或漏读
    if len_ratio < 0.75:
        return {
            "verdict": "fail",
            "reason": "possible_truncation_or_omission",
            "charSimilarity": round(raw_ratio, 4),
            "phoneticSimilarity": round(phonetic_ratio, 4),
            "notes": matched_homophones,
        }

    if phonetic_ratio >= 0.92:
        return {
            "verdict": "phonetic_suspect",
            "reason": "likely_asr_homophone_confusion",
            "charSimilarity": round(raw_ratio, 4),
            "phoneticSimilarity": round(phonetic_ratio, 4),
            "notes": matched_homophones or ["近音字差异，建议人工试听确认后按 SHA 放行，勿盲目重生"],
        }

    return {
        "verdict": "fail",
        "reason": "content_mismatch",
        "charSimilarity": round(raw_ratio, 4),
        "phoneticSimilarity": round(phonetic_ratio, 4),
        "notes": matched_homophones,
    }
