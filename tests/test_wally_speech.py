import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from wally_speech.align_dub import (
    audit_spoken_vs_asr,
    detect_speech_bounds,
    project_word_clock_to_display,
    split_cues_preserving_numbers,
    tokenize_display_text,
)
from wally_speech.audio import ANKER_OPUS_FRAME_BYTES, is_raw_anker_opus, mux_anker_raw_opus_to_ogg
from wally_speech.diarize import IntervalTree, assign_speakers_to_words
from wally_speech.models import check_environment
from wally_speech.pipeline import apply_hotword_corrections, load_hotword_map


class WallySpeechUnitTests(unittest.TestCase):
    def test_unified_models_all_cached(self):
        report = check_environment()
        self.assertTrue(report["unifiedStackReady"], msg=json.dumps(report, ensure_ascii=False))
        for key in ("asr", "aligner", "vad", "segmentation", "embedding"):
            self.assertTrue(report["models"][key]["ready"], msg=f"{key} missing")

    def test_interval_tree_word_speaker_assignment(self):
        turns = [(0.0, 4.5, "s1"), (4.8, 9.2, "s2"), (9.5, 14.0, "s1")]
        words = [
            {"word": "你好", "start": 0.5, "end": 1.1},
            {"word": "世界", "start": 4.9, "end": 5.5},
            {"word": "过渡", "start": 4.6, "end": 4.7},  # 空隙内按最近中心归属
        ]
        assigned = assign_speakers_to_words(turns, words, fill_nearest=True)
        self.assertEqual(assigned[0]["speaker"], "s1")
        self.assertEqual(assigned[1]["speaker"], "s2")
        self.assertIn(assigned[2]["speaker"], {"s1", "s2"})

    def test_display_projection_preserves_numbers_and_ranges(self):
        display = "尤雷克跑了112.2英里，炎症降低了5%–10%。"
        tokens = tokenize_display_text(display)
        self.assertIn("112.2", tokens)
        self.assertIn("5%–10%", tokens)

        # 模拟配音专用稿朗读“一百一十二点二英里”“百分之五至百分之十”后的逐字时钟
        aligned_words = [
            {"word": "尤", "start": 0.10, "end": 0.25},
            {"word": "雷", "start": 0.25, "end": 0.40},
            {"word": "克", "start": 0.40, "end": 0.55},
            {"word": "跑", "start": 0.55, "end": 0.75},
            {"word": "了", "start": 0.75, "end": 0.90},
            {"word": "一百一十二点二", "start": 0.90, "end": 2.10},
            {"word": "英", "start": 2.10, "end": 2.30},
            {"word": "里", "start": 2.30, "end": 2.50},
            {"word": "炎", "start": 2.80, "end": 3.00},
            {"word": "症", "start": 3.00, "end": 3.20},
            {"word": "降", "start": 3.20, "end": 3.40},
            {"word": "低", "start": 3.40, "end": 3.60},
            {"word": "了", "start": 3.60, "end": 3.75},
            {"word": "百分之五至百分之十", "start": 3.75, "end": 5.10},
        ]
        projected = project_word_clock_to_display(display, aligned_words, speech_onset=0.08, speech_offset=5.28)
        num_tok = next(t for t in projected if t["token"] == "112.2")
        rng_tok = next(t for t in projected if t["token"] == "5%–10%")
        # 112.2 必须精确落在 `了`(0.90s) 与 `英`(2.10s) 之间
        self.assertAlmostEqual(num_tok["start"], 0.90, places=2)
        self.assertAlmostEqual(num_tok["end"], 2.10, places=2)
        # 句尾必须覆盖真实声学尾界 5.28s，不漏尾音
        self.assertGreaterEqual(projected[-1]["end"], 5.28)
        self.assertGreaterEqual(rng_tok["start"], 3.75)

        # 测试去标点模式不会把 112.2 变成 112点2 或 1122，且每条 <=25 单位
        cues = split_cues_preserving_numbers(projected, max_units=12, strip_clause_punct=True)
        joined = "".join(c["text"] for c in cues)
        self.assertIn("112.2英里", joined)
        self.assertIn("5%–10%", joined)
        self.assertNotIn("点", joined)
        self.assertNotIn("，", joined)

    def test_homophone_aware_qa_avoids_false_regeneration(self):
        # The Game Changers 真实案例：壶铃 -> 狐狸，锋线 -> 风险，犬齿 -> 全齿
        r1 = audit_spoken_vs_asr("每天用壶铃训练锋线球员的犬齿力量", "每天用狐狸训练风险球员的全齿力量")
        self.assertEqual(r1["verdict"], "phonetic_suspect")

        # 真实截断缺尾必须判 fail
        r2 = audit_spoken_vs_asr("每天用壶铃训练锋线球员的犬齿力量与爆发力", "每天用壶铃训练")
        self.assertEqual(r2["verdict"], "fail")

    def test_hotword_correction(self):
        hw = load_hotword_map()
        raw = "电影公司一般都是用perme或者用final cash嘛，现在拆GPT都不如cloud强。"
        fixed = apply_hotword_corrections(raw, hw)
        self.assertIn("Premiere", fixed)
        self.assertIn("Final Cut", fixed)
        self.assertIn("ChatGPT", fixed)
        self.assertIn("Claude", fixed)

    def test_anker_opus_mux_header(self):
        fake_raw = (b"\xbc\x01\x02\x03" + b"\x00" * (ANKER_OPUS_FRAME_BYTES - 4)) * 3
        with tempfile.NamedTemporaryFile(suffix=".opus") as tf:
            tf.write(fake_raw)
            tf.flush()
            self.assertTrue(is_raw_anker_opus(Path(tf.name)))
        ogg = mux_anker_raw_opus_to_ogg(fake_raw)
        self.assertTrue(ogg.startswith(b"OggS"))
        self.assertIn(b"OpusHead", ogg)
        self.assertIn(b"AnkerRecorder", ogg)


if __name__ == "__main__":
    unittest.main()
