# -*- coding: utf-8 -*-
"""
Absolute-Timestamp Alignment Engine for the Custom Pipeline.

Places each TTS audio segment at its absolute timestamp position,
with hard quality limits on atempo and gap-aware fallback logic.

Core invariant: segments are NEVER accumulated. Each segment's position
comes from its golden start_time, independent of all other segments.

Priority: natural speech > use available gap > hard trim
MAX_ATEMPO is a hard ceiling (default 1.30). Never exceeded.
"""
import os
import shutil
from pathlib import Path
from typing import List

from pydub import AudioSegment

from videotrans.configure.config import params, logger
from videotrans.task._pipeline_segment import PipelineSegment
from videotrans.tts._capcut_tts import measure_audio_duration


def get_max_atempo() -> float:
    """Get the hard atempo ceiling from configuration."""
    return float(params.get('custom_pipeline_max_atempo', 1.30))


def get_max_rewrite_rounds() -> int:
    """Get maximum DeepSeek rewrite iterations from configuration."""
    return int(params.get('custom_pipeline_max_shorten_rounds', 2))


def align_segment(
    seg: PipelineSegment,
    deepseek_shorten_fn=None,
    tts_generate_fn=None,
) -> PipelineSegment:
    """
    Determine and apply alignment action for a single segment.

    Uses target_duration_ms for fitting. hard_duration_ms for absolute limit.

    Args:
        seg: PipelineSegment with audio_file and final_tts_duration_ms set.
        deepseek_shorten_fn: Callable(seg, target_ms) -> shortened_text.
                             Required if rewrite loop may be needed.
        tts_generate_fn: Callable(seg) -> seg with new audio.
                         Required if rewrite loop may be needed.

    Returns:
        Segment with alignment_action, final_atempo, final_audio_duration_ms set.
    """
    MAX_ATEMPO = get_max_atempo()
    slot = seg.target_duration_ms
    actual = seg.final_tts_duration_ms

    if slot <= 0:
        logger.warning(
            f"[Align] seg {seg.seg_id}: target_duration_ms={slot}ms (invalid). "
            f"Skipping alignment."
        )
        seg.alignment_action = "pad_silence"
        seg.final_atempo = 1.0
        seg.final_audio_duration_ms = actual
        seg.duration_ratio = 0.0
        return seg

    if actual <= slot:
        # CASE 1: Audio fits naturally — pad silence
        seg.alignment_action = "pad_silence"
        seg.final_atempo = 1.0
        _pad_silence(seg.audio_file, slot - actual)

    else:
        required_atempo = actual / slot

        if required_atempo <= MAX_ATEMPO:
            # CASE 2: Gentle speedup within quality limit
            seg.alignment_action = "atempo"
            seg.final_atempo = required_atempo
            _apply_atempo(seg.audio_file, required_atempo)

        else:
            # CASE 3: Too long — enter rewrite loop
            seg = _rewrite_loop(
                seg, deepseek_shorten_fn, tts_generate_fn, MAX_ATEMPO
            )

    # Recalculate final values from the actual file AFTER all modifications
    seg.final_audio_duration_ms = measure_audio_duration(seg.audio_file)
    seg.duration_ratio = seg.final_tts_duration_ms / slot if slot > 0 else 0.0

    logger.info(
        f"[Align] seg {seg.seg_id}: action={seg.alignment_action}, "
        f"atempo={seg.final_atempo:.3f}, "
        f"initial_tts={seg.initial_tts_duration_ms}ms, "
        f"final_tts={seg.final_tts_duration_ms}ms, "
        f"final_audio={seg.final_audio_duration_ms}ms, "
        f"target_slot={slot}ms, ratio={seg.duration_ratio:.3f}"
    )

    return seg


def _rewrite_loop(
    seg: PipelineSegment,
    deepseek_shorten_fn,
    tts_generate_fn,
    max_atempo: float,
) -> PipelineSegment:
    """
    DeepSeek shorten → TTS → measure → check.
    Repeats up to MAX_REWRITE_ROUNDS.
    NEVER applies atempo > max_atempo.
    """
    MAX_ROUNDS = get_max_rewrite_rounds()
    slot = seg.target_duration_ms

    for round_num in range(1, MAX_ROUNDS + 1):
        seg.rewrite_rounds = round_num

        if deepseek_shorten_fn and tts_generate_fn:
            logger.info(
                f"[Align] seg {seg.seg_id}: rewrite round {round_num}/{MAX_ROUNDS}"
            )

            # 1. Ask DeepSeek to shorten
            shortened = deepseek_shorten_fn(seg, slot)
            seg.translated_text = shortened

            # 2. Re-generate TTS
            seg = tts_generate_fn(seg)
            seg.final_tts_duration_ms = measure_audio_duration(seg.audio_file)

            # 3. Check result
            ratio = seg.final_tts_duration_ms / slot if slot > 0 else 0

            if ratio <= 1.0:
                seg.alignment_action = "rewrite_then_pad"
                seg.final_atempo = 1.0
                _pad_silence(seg.audio_file, slot - seg.final_tts_duration_ms)
                return seg

            if ratio <= max_atempo:
                seg.alignment_action = "rewrite_then_atempo"
                seg.final_atempo = ratio
                _apply_atempo(seg.audio_file, ratio)
                return seg
        else:
            logger.warning(
                f"[Align] seg {seg.seg_id}: No rewrite/TTS functions provided, "
                f"skipping rewrite loop"
            )
            break

    # --- Exhausted rewrite rounds ---
    ratio = seg.final_tts_duration_ms / slot if slot > 0 else 0
    capped_atempo = min(ratio, max_atempo)
    seg.final_atempo = capped_atempo
    _apply_atempo(seg.audio_file, capped_atempo)

    # Check if audio after capped atempo fits in the gap (hard_end)
    audio_after_atempo_ms = measure_audio_duration(seg.audio_file)

    if audio_after_atempo_ms <= seg.hard_duration_ms:
        # Speech extends past target_end but fits before next segment starts
        seg.alignment_action = "duration_fit_failed_used_gap"
        logger.warning(
            f"[Align] seg {seg.seg_id}: DURATION_FIT_FAILED_USED_GAP — "
            f"audio {audio_after_atempo_ms}ms fits in gap "
            f"(hard_end={seg.hard_end}ms)"
        )
    else:
        # Must hard-trim at hard_end — this is handled in assemble_voice_track
        seg.alignment_action = "duration_fit_failed_trimmed"
        logger.error(
            f"[Align] seg {seg.seg_id}: DURATION_FIT_FAILED_TRIMMED — "
            f"audio {audio_after_atempo_ms}ms exceeds hard_end={seg.hard_end}ms. "
            f"Will be hard-trimmed at assembly."
        )

    return seg


def assemble_voice_track(
    segments: List[PipelineSegment],
    total_duration_ms: int,
    output_file: str,
) -> str:
    """
    Build a single voice track by overlaying segments at absolute timestamps.

    Priority: natural speech > use available gap > hard trim
    Two segments NEVER overlap in the final output.

    Args:
        segments: All PipelineSegments after alignment.
        total_duration_ms: Total video/audio duration for track length.
        output_file: Path to write the assembled voice track WAV.

    Returns:
        Path to the assembled voice track file.
    """
    logger.info(
        f"[Assembly] Building voice track: {len(segments)} segments, "
        f"{total_duration_ms}ms total"
    )

    voice_track = AudioSegment.silent(duration=total_duration_ms)

    for seg in segments:
        if not seg.audio_file or not Path(seg.audio_file).exists():
            logger.warning(
                f"[Assembly] seg {seg.seg_id}: no audio file, skipping"
            )
            continue

        audio = AudioSegment.from_wav(seg.audio_file)

        # Hard ceiling: NEVER cross hard_end (= next segment start_time)
        max_allowed_ms = seg.hard_duration_ms
        if len(audio) > max_allowed_ms:
            original_len = len(audio)
            audio = audio[:max_allowed_ms]
            logger.warning(
                f"[Assembly] seg {seg.seg_id}: hard-trimmed from "
                f"{original_len}ms to {max_allowed_ms}ms to prevent overlap"
            )

        # Overlay at absolute start_time position
        voice_track = voice_track.overlay(audio, position=seg.start_time)

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    voice_track.export(output_file, format="wav")

    logger.info(f"[Assembly] Voice track written: {output_file}")
    return output_file


def _pad_silence(audio_file: str, pad_ms: int) -> None:
    """Append silence to an audio file to reach target duration."""
    if pad_ms <= 0:
        return

    audio = AudioSegment.from_wav(audio_file)
    silence = AudioSegment.silent(
        duration=pad_ms,
        frame_rate=audio.frame_rate,
    ).set_channels(audio.channels).set_sample_width(audio.sample_width)

    padded = audio + silence
    padded.export(audio_file, format="wav")


def _apply_atempo(audio_file: str, atempo: float) -> None:
    """
    Apply atempo speedup to an audio file using FFmpeg.

    FFmpeg atempo filter supports values between 0.5 and 100.0.
    For our use case, values are typically 1.0 to 1.3.
    """
    if abs(atempo - 1.0) < 0.005:
        return  # negligible, skip

    from videotrans.util.help_ffmpeg import runffmpeg

    tmp_file = audio_file + ".atempo.wav"

    cmd = [
        "-y",
        "-i", os.path.basename(audio_file),
        "-af", f"atempo={atempo:.6f}",
        "-c:a", "pcm_s16le",
        os.path.basename(tmp_file),
    ]

    work_dir = str(Path(audio_file).parent)
    runffmpeg(cmd, cmd_dir=work_dir)

    if Path(tmp_file).exists() and Path(tmp_file).stat().st_size > 0:
        shutil.move(tmp_file, audio_file)
    else:
        logger.error(f"[atempo] Failed to apply atempo={atempo} to {audio_file}")
