# -*- coding: utf-8 -*-
"""
Core data structures for the Custom Video Translation Pipeline.

PipelineSegment is the shared data structure that flows through all pipeline stages.
The golden timeline (start_time, end_time) from CapCut STT is IMMUTABLE.
"""
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional

try:
    from videotrans.configure.config import logger
except Exception:
    import logging
    logger = logging.getLogger("CustomPipeline")


@dataclass
class PipelineSegment:
    """
    A single subtitle segment flowing through the custom pipeline.

    Lifecycle:
        CapCut STT → DeepSeek translate → CapCut TTS → FFmpeg align

    The golden timeline fields (start_time, end_time, duration_ms) are set once
    by CapCut STT and NEVER modified downstream.
    """
    # --- Identity (immutable after creation) ---
    seg_id: int = 0                      # 1-based segment index

    # --- Golden timeline from CapCut STT (IMMUTABLE) ---
    original_text: str = ""              # source language text
    start_time: int = 0                  # ms — absolute position in video
    end_time: int = 0                    # ms — original subtitle end
    duration_ms: int = 0                 # end_time - start_time

    # --- Overlap-resolved boundaries (computed once after STT) ---
    target_end: int = 0                  # min(end_time, next_seg.start_time) for fitting
    hard_end: int = 0                    # next_seg.start_time — absolute no-cross boundary
    target_duration_ms: int = 0          # target_end - start_time
    hard_duration_ms: int = 0            # hard_end - start_time

    # --- Translation output ---
    translated_text: str = ""            # Vietnamese translation from DeepSeek
    language_code: str = ""              # detected source language (ISO 639-1)

    # --- TTS output ---
    audio_file: str = ""                 # path to generated .wav for this segment

    # --- Duration tracking ---
    initial_tts_duration_ms: int = 0     # first TTS attempt duration (before any rewrite)
    final_tts_duration_ms: int = 0       # duration after last rewrite+TTS (before alignment)
    final_audio_duration_ms: int = 0     # duration after alignment (atempo/pad/trim applied)

    # --- Alignment diagnostics ---
    duration_ratio: float = 0.0          # final_tts_duration_ms / target_duration_ms
    alignment_action: str = ""           # see ALIGNMENT_ACTIONS below
    rewrite_rounds: int = 0              # how many DeepSeek shorten iterations were used
    final_atempo: float = 1.0            # actual atempo factor applied (1.0 = none)

    def to_dict(self) -> dict:
        """Serialize for debug report (avoids dataclass internal fields)."""
        return {
            "seg_id": self.seg_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "target_end": self.target_end,
            "hard_end": self.hard_end,
            "target_duration_ms": self.target_duration_ms,
            "hard_duration_ms": self.hard_duration_ms,
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "language_code": self.language_code,
            "initial_tts_duration_ms": self.initial_tts_duration_ms,
            "final_tts_duration_ms": self.final_tts_duration_ms,
            "final_audio_duration_ms": self.final_audio_duration_ms,
            "duration_ratio": round(self.duration_ratio, 4),
            "alignment_action": self.alignment_action,
            "rewrite_rounds": self.rewrite_rounds,
            "final_atempo": round(self.final_atempo, 4),
        }


# Valid alignment_action values
ALIGNMENT_ACTIONS = {
    "pad_silence",               # Audio ≤ slot → natural speed, silence padded
    "atempo",                    # Audio slightly > slot, atempo ≤ MAX_ATEMPO
    "rewrite_then_pad",          # After rewrite, audio ≤ slot
    "rewrite_then_atempo",       # After rewrite, gentle atempo ≤ MAX_ATEMPO
    "duration_fit_failed_used_gap",   # Exhausted rewrites, capped atempo, fits in gap
    "duration_fit_failed_trimmed",    # Exhausted rewrites, capped atempo, hard-trimmed
}


def resolve_overlaps(
    segments: List[PipelineSegment],
    total_video_duration_ms: int
) -> List[PipelineSegment]:
    """
    Compute effective boundaries for each segment to prevent audio overlap.

    For each segment:
        target_end = min(end_time, next_segment.start_time)
        hard_end   = next_segment.start_time  (for last segment: total_video_duration_ms)

    Golden start_time is NEVER modified.

    Args:
        segments: List of PipelineSegment with start_time/end_time set.
        total_video_duration_ms: Total video duration for last-segment boundary.

    Returns:
        Same list with target_end, hard_end, target_duration_ms, hard_duration_ms computed.
    """
    n = len(segments)
    for i, seg in enumerate(segments):
        if i < n - 1:
            next_start = segments[i + 1].start_time
            seg.target_end = min(seg.end_time, next_start)
            seg.hard_end = next_start
        else:
            # Last segment: hard boundary is video end
            seg.target_end = seg.end_time
            seg.hard_end = max(seg.end_time, total_video_duration_ms)

        seg.target_duration_ms = max(0, seg.target_end - seg.start_time)
        seg.hard_duration_ms = max(0, seg.hard_end - seg.start_time)

        if seg.target_end < seg.end_time:
            logger.warning(
                f"[Overlap] seg {seg.seg_id}: original end={seg.end_time}ms "
                f"clipped to target_end={seg.target_end}ms "
                f"(next seg starts at {segments[i + 1].start_time}ms)"
            )

    return segments
