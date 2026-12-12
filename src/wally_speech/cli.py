"""wally-speech 命令行接口：统一服务纪录片译制（wally-dubbing）、WallyTS 会议纪要与通用 ASR。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from .models import check_environment
from .pipeline import (
    align_and_audit_dub_segment,
    render_markdown_transcript,
    render_srt,
    render_wallyts_plain_text,
    transcribe_pipeline,
)


def _write_json(data: Dict, output_path: str | None) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if output_path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload)


def cmd_doctor(_args: argparse.Namespace) -> int:
    report = check_environment()
    _write_json(report, None)
    return 0 if report["status"] == "ok" else 1


def cmd_transcribe(args: argparse.Namespace) -> int:
    speaker_labels = json.loads(args.speaker_names) if args.speaker_names else None
    res = transcribe_pipeline(
        Path(args.input),
        num_speakers=args.speakers,
        enable_diarization=not args.no_speakers,
        hotwords_path=Path(args.hotwords) if args.hotwords else None,
        speaker_labels=speaker_labels,
        start_sec=args.start,
        duration_sec=args.duration,
    )
    if args.md:
        md_p = Path(args.md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(render_markdown_transcript(res, title=args.title), encoding="utf-8")
    if args.srt:
        srt_p = Path(args.srt)
        srt_p.parent.mkdir(parents=True, exist_ok=True)
        cues = [
            {
                "start": t["start"],
                "end": t["end"],
                "text": f"{t['speaker']}：{t['text']}" if res["speakerCount"] > 1 else t["text"],
            }
            for t in res["turns"]
        ]
        srt_p.write_text(render_srt(cues), encoding="utf-8")

    if args.wallyts_text:
        sys.stdout.write(render_wallyts_plain_text(res) + "\n")
        if args.output:
            Path(args.output).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0

    if not args.include_words:
        res = {k: v for k, v in res.items() if k != "words"}
    _write_json(res, args.output)
    return 0


def cmd_align_dub(args: argparse.Namespace) -> int:
    inp = Path(args.input)
    # 支持两种输入：① 单条音频 + --spoken-text / --display-text；② wally-dubbing 的批量任务 JSON
    if inp.suffix.lower() == ".json":
        job = json.loads(inp.read_text(encoding="utf-8"))
        hints: Dict[str, Dict[str, str]] = {}
        if args.speech_hints:
            hints = json.loads(Path(args.speech_hints).read_text(encoding="utf-8"))

        all_cues: List[Dict] = []
        seg_reports: List[Dict] = []
        counts = {"pass": 0, "phonetic_suspect": 0, "fail": 0, "missing_audio": 0}

        for seg in job.get("segments", []):
            sid = seg["id"]
            disp_text = seg["text"]
            spoken_text = seg.get("spokenText") or disp_text
            for orig_sub, rep_sub in (hints.get(sid) or {}).items():
                spoken_text = spoken_text.replace(orig_sub, rep_sub)

            wav_candidate = seg.get("audioPath") or seg.get("output") or seg.get("wav")
            if not wav_candidate and args.audio_dir:
                cand = Path(args.audio_dir) / f"{sid}.wav"
                if cand.is_file():
                    wav_candidate = str(cand)

            if not wav_candidate or not Path(wav_candidate).is_file():
                counts["missing_audio"] += 1
                seg_reports.append({"id": sid, "status": "missing_audio"})
                continue

            item_res = align_and_audit_dub_segment(
                Path(wav_candidate),
                spoken_text=spoken_text,
                display_text=disp_text,
                max_cue_units=args.max_units,
                strip_clause_punct=args.strip_punct,
                hotwords_path=Path(args.hotwords) if args.hotwords else None,
            )
            offset = float(seg.get("start", 0.0))
            shifted_cues = [
                {
                    "start": round(offset + c["start"], 3),
                    "end": round(offset + c["end"], 3),
                    "text": c["text"],
                    "segmentId": sid,
                }
                for c in item_res["cues"]
            ]
            all_cues.extend(shifted_cues)
            verdict = item_res["qa"]["verdict"]
            counts[verdict] = counts.get(verdict, 0) + 1
            seg_reports.append({
                "id": sid,
                "speaker": seg.get("speaker"),
                "start": offset,
                "speechDurationSec": round(item_res["speechBounds"]["end"] - item_res["speechBounds"]["start"], 3),
                "recognizedText": item_res["recognizedText"],
                "qa": item_res["qa"],
                "cues": shifted_cues,
            })

        if args.srt:
            Path(args.srt).parent.mkdir(parents=True, exist_ok=True)
            Path(args.srt).write_text(render_srt(all_cues), encoding="utf-8")

        summary = {
            "status": "ok",
            "job": str(inp.resolve()),
            "counts": counts,
            "cueCount": len(all_cues),
            "segments": seg_reports,
        }
        _write_json(summary, args.output)
        return 0 if counts["fail"] == 0 else 2

    if not args.spoken_text:
        sys.stderr.write("单音频对齐模式需要提供 --spoken-text。\n")
        return 1

    res = align_and_audit_dub_segment(
        inp,
        spoken_text=args.spoken_text,
        display_text=args.display_text,
        max_cue_units=args.max_units,
        strip_clause_punct=args.strip_punct,
        hotwords_path=Path(args.hotwords) if args.hotwords else None,
    )
    if args.srt:
        Path(args.srt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.srt).write_text(render_srt(res["cues"]), encoding="utf-8")
    _write_json(res, args.output)
    return 0 if res["qa"]["verdict"] != "fail" else 2


def cmd_wallyts_enrich(args: argparse.Namespace) -> int:
    """为 WallyTS 会议目录补充带说话人分离和时间轴的 `diarized_transcript.md` 与 `segments.json`。
    遵循 WallyTS 契约：绝不覆盖由 WallyTS 进程独占维护的 `transcript.md` 与 `notes.md`。
    """
    audio_path = Path(args.audio).resolve()
    meeting_dir = Path(args.meeting_dir).resolve()
    meeting_dir.mkdir(parents=True, exist_ok=True)

    title = args.title
    orig_transcript = meeting_dir / "transcript.md"
    if not title and orig_transcript.is_file():
        first_line = orig_transcript.read_text(encoding="utf-8").splitlines()[:1]
        if first_line and first_line[0].startswith("# "):
            title = first_line[0][2:].strip()

    res = transcribe_pipeline(
        audio_path,
        num_speakers=args.speakers,
        enable_diarization=True,
        hotwords_path=Path(args.hotwords) if args.hotwords else None,
        start_sec=args.start,
        duration_sec=args.duration,
    )
    md_path = meeting_dir / "diarized_transcript.md"
    seg_path = meeting_dir / "segments.json"
    md_path.write_text(render_markdown_transcript(res, title=title), encoding="utf-8")

    compact = {k: v for k, v in res.items() if k != "words"}
    seg_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    out = {
        "status": "ok",
        "meetingDir": str(meeting_dir),
        "diarizedMarkdown": str(md_path),
        "segmentsJson": str(seg_path),
        "speakerCount": res["speakerCount"],
        "turnCount": res["turnCount"],
        "backend": res["backend"],
    }
    _write_json(out, None)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wally-speech", description="统一本地语音引擎（ASR + 强制对齐 + 声纹说话人分离）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="检查统一模型底座缓存与推理后端状态")
    p_doc.set_defaults(func=cmd_doctor)

    p_tr = sub.add_parser("transcribe", help="转写音频/视频/录音豆 .opus 并执行说话人分离与热词纠偏")
    p_tr.add_argument("input", help="输入音频/视频或安克录音豆 .opus 路径")
    p_tr.add_argument("--speakers", type=int, default=None, help="已知说话人数量（可选）")
    p_tr.add_argument("--no-speakers", action="store_true", help="禁用说话人分离（单人模式）")
    p_tr.add_argument("--speaker-names", default=None, help='说话人映射 JSON，如 \'{"s1":"主持人","s2":"嘉宾"}\'')
    p_tr.add_argument("--hotwords", default=None, help="自定义热词纠偏 JSON 路径")
    p_tr.add_argument("--title", default=None, help="Markdown 输出标题")
    p_tr.add_argument("--start", type=float, default=None, help="起始秒数（可选裁剪）")
    p_tr.add_argument("--duration", type=float, default=None, help="持续秒数（可选裁剪）")
    p_tr.add_argument("--include-words", action="store_true", help="在输出 JSON 中保留完整逐字词数组")
    p_tr.add_argument("--wallyts-text", action="store_true", help="直接向 stdout 输出供 WallyTS 写入的分角色纯文本")
    p_tr.add_argument("-o", "--output", default=None, help="保存结果 JSON 路径")
    p_tr.add_argument("--md", default=None, help="导出分角色时间轴 Markdown 路径")
    p_tr.add_argument("--srt", default=None, help="导出 SRT 字幕路径")
    p_tr.set_defaults(func=cmd_transcribe)

    p_al = sub.add_parser("align-dub", help="纪录片配音专用：配音稿→正规字幕原稿安全重定时与同音容错质检")
    p_al.add_argument("input", help="单句配音 WAV 路径，或 wally-dubbing 任务 dub.json 路径")
    p_al.add_argument("--spoken-text", default=None, help="配音实际朗读文本（如：一百一十二点二英里）")
    p_al.add_argument("--display-text", default=None, help="正规存档显示字幕文本（如：112.2 英里）")
    p_al.add_argument("--audio-dir", default=None, help="批量模式下按句子 id 查找 WAV 的目录")
    p_al.add_argument("--speech-hints", default=None, help="tts-speech-hints.json 路径")
    p_al.add_argument("--max-units", type=int, default=25, help="单条字幕最大汉字宽度（默认 25，对齐 BaoCut 上限）")
    p_al.add_argument("--strip-punct", action="store_true", help="清理句中标点但严格保护小数点、百分号、负号和范围")
    p_al.add_argument("--hotwords", default=None, help="自定义热词 JSON 路径")
    p_al.add_argument("-o", "--output", default=None, help="保存对齐与质检 JSON 路径")
    p_al.add_argument("--srt", default=None, help="导出重定时后的正规显示字幕 SRT 路径")
    p_al.set_defaults(func=cmd_align_dub)

    p_wt = sub.add_parser("wallyts-enrich", help="为 WallyTS 会议生成分角色时间轴文稿（不覆盖原 transcript.md）")
    p_wt.add_argument("--audio", required=True, help="录音豆 .opus 或会议音频路径")
    p_wt.add_argument("--meeting-dir", required=True, help="WallyTS 会议子目录路径")
    p_wt.add_argument("--speakers", type=int, default=None, help="已知说话人数（可选）")
    p_wt.add_argument("--title", default=None, help="覆盖标题（默认读取原 transcript.md 首行）")
    p_wt.add_argument("--hotwords", default=None, help="自定义热词 JSON 路径")
    p_wt.add_argument("--start", type=float, default=None, help="起始秒数")
    p_wt.add_argument("--duration", type=float, default=None, help="持续秒数")
    p_wt.set_defaults(func=cmd_wallyts_enrich)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
