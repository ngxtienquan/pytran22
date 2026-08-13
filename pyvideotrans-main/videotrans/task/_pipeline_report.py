# -*- coding: utf-8 -*-
"""
Debug report generator for the Custom Video Translation Pipeline.

Produces a per-video JSON file with full diagnostic metadata for every segment,
enabling post-hoc analysis of alignment decisions, rewrite cycles, and duration fits.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import List

try:
    from videotrans.configure.config import logger
except Exception:
    import logging
    logger = logging.getLogger("CustomPipeline")
from videotrans.task._pipeline_segment import PipelineSegment


def generate_debug_report(
    segments: List[PipelineSegment],
    output_dir: str,
    video_name: str,
    extra_metadata: dict = None
) -> str:
    """
    Write a JSON debug report for a processed video.

    Args:
        segments: All PipelineSegments after alignment.
        output_dir: Directory to write the report file.
        video_name: Base name of the source video (without extension).
        extra_metadata: Optional dict of additional top-level fields
                        (e.g. detected language, backend used).

    Returns:
        Absolute path to the written report file.
    """
    duration_fit_failed = [
        s for s in segments
        if s.alignment_action.startswith("duration_fit_failed")
    ]
    rewritten = [s for s in segments if s.rewrite_rounds > 0]

    report = {
        "video": video_name,
        "timestamp": datetime.now().isoformat(),
        "total_segments": len(segments),
        "duration_fit_failed_count": len(duration_fit_failed),
        "duration_fit_failed_used_gap_count": sum(
            1 for s in duration_fit_failed
            if s.alignment_action == "duration_fit_failed_used_gap"
        ),
        "duration_fit_failed_trimmed_count": sum(
            1 for s in duration_fit_failed
            if s.alignment_action == "duration_fit_failed_trimmed"
        ),
        "rewrite_count": len(rewritten),
        "total_rewrite_rounds": sum(s.rewrite_rounds for s in rewritten),
    }

    if extra_metadata:
        report["metadata"] = extra_metadata

    report["segments"] = [seg.to_dict() for seg in segments]

    # Summary of problematic segments at the top for quick scanning
    if duration_fit_failed:
        report["problematic_segments"] = [
            {
                "seg_id": s.seg_id,
                "action": s.alignment_action,
                "target_duration_ms": s.target_duration_ms,
                "final_tts_duration_ms": s.final_tts_duration_ms,
                "final_atempo": round(s.final_atempo, 4),
                "rewrite_rounds": s.rewrite_rounds,
                "translated_text": s.translated_text[:80] + ("..." if len(s.translated_text) > 80 else ""),
            }
            for s in duration_fit_failed
        ]

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    report_path = str(Path(output_dir) / f"{video_name}_pipeline_report.json")

    Path(report_path).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    logger.info(f"[Pipeline Report] {len(segments)} segments, "
                f"{len(duration_fit_failed)} fit failures → {report_path}")
    return report_path
