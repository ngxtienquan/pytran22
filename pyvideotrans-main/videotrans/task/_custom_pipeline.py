# -*- coding: utf-8 -*-
"""
Custom Video Translation Pipeline Orchestrator.

Coordinates the full flow:
    Prepare → LID → CapCut STT → Overlap Resolution → DeepSeek Translation
    → CapCut TTS (per-segment) → Alignment → Voice Track Assembly
    → FFmpeg Final Mux → Debug Report

Invocable from GUI, CLI, or WebUI.
"""
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from videotrans.configure.base import BaseCon
from videotrans.configure.config import params, settings, logger, app_cfg
from videotrans.configure import config
from videotrans.task._pipeline_segment import PipelineSegment, resolve_overlaps
from videotrans.task._pipeline_report import generate_debug_report
from videotrans.task._absolute_align import (
    align_segment, assemble_voice_track,
)
from videotrans.recognition._lid import FastWhisperLID
from videotrans.recognition._lang_map import map_lang_code
from videotrans.tts._capcut_tts import CapCutTTS, measure_audio_duration
from videotrans.translator._deepseek_duration import DeepSeekDurationTranslator
from videotrans.translator._deepseek_validator import TranslationValidator
from videotrans.util.help_ffmpeg import get_video_duration, runffmpeg, conver_to_16k
from videotrans.util.help_srt import ms_to_time_string


@dataclass
class CustomPipeline(BaseCon):
    """
    Orchestrates the custom video translation pipeline.

    Usage:
        pipeline = CustomPipeline(
            video_file="path/to/video.mp4",
            output_dir="path/to/output/",
            uuid="unique-task-id",
        )
        pipeline.run()
    """
    video_file: str = ""
    output_dir: str = ""
    uuid: str = ""
    cache_folder: str = ""

    # Pipeline state
    segments: List[PipelineSegment] = field(default_factory=list)
    detected_language: str = ""
    total_video_duration_ms: int = 0
    novoice_mp4: str = ""
    source_wav: str = ""
    voice_track_file: str = ""

    def __post_init__(self):
        super().__post_init__()
        if not self.cache_folder:
            self.cache_folder = f"{config.TEMP_DIR}/{self.uuid}"
        Path(self.cache_folder).mkdir(parents=True, exist_ok=True)
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    def run(self) -> str:
        """
        Execute the full pipeline.

        Returns:
            Path to the final output video file.
        """
        start_time = time.time()
        video_name = Path(self.video_file).stem

        try:
            # --- STEP 1: Prepare ---
            self.signal(text="[Pipeline] Step 1/8: Preparing video...")
            self._prepare()

            # --- STEP 2: Language Identification ---
            self.signal(text="[Pipeline] Step 2/8: Detecting language...")
            self._detect_language()

            # --- STEP 3: CapCut STT ---
            self.signal(text="[Pipeline] Step 3/8: Transcribing (CapCut STT)...")
            self._transcribe()

            # --- STEP 4: Overlap Resolution ---
            self.signal(text="[Pipeline] Step 4/8: Resolving overlaps...")
            self._resolve_overlaps()

            # --- STEP 5: DeepSeek Translation ---
            self.signal(text="[Pipeline] Step 5/8: Translating (DeepSeek)...")
            self._translate()

            # --- STEP 6: TTS + Alignment ---
            self.signal(text="[Pipeline] Step 6/8: TTS + Alignment...")
            self._synthesize_and_align()

            # --- STEP 7: Assemble Voice Track ---
            self.signal(text="[Pipeline] Step 7/8: Assembling voice track...")
            self._assemble_voice_track()

            # --- STEP 8: Final Mux ---
            self.signal(text="[Pipeline] Step 8/8: Final video mux...")
            final_video = self._final_mux(video_name)

            # --- Generate Debug Report ---
            if params.get('custom_pipeline_generate_report', True):
                generate_debug_report(
                    segments=self.segments,
                    output_dir=self.output_dir,
                    video_name=video_name,
                    extra_metadata={
                        "source_language": self.detected_language,
                        "stt_backend": params.get('capcut_stt_backend', 'volcengine'),
                        "tts_backend": params.get('capcut_tts_backend', 'doubao_volcengine'),
                        "tts_voice": params.get('doubao_tts_voice', ''),
                        "max_atempo": float(params.get('custom_pipeline_max_atempo', 1.30)),
                        "total_duration_seconds": round(time.time() - start_time, 1),
                    },
                )

            elapsed = time.time() - start_time
            self.signal(
                text=f"[Pipeline] Complete! {len(self.segments)} segments "
                     f"processed in {elapsed:.1f}s → {final_video}"
            )
            return final_video

        except Exception as e:
            logger.exception(f"[Pipeline] Failed: {e}", exc_info=True)
            raise

    # ─── Stage Implementations ───────────────────────────────────────────

    def _prepare(self) -> None:
        """Extract audio from video and create muted video."""
        self.novoice_mp4 = f"{self.cache_folder}/novoice.mp4"
        self.source_wav = f"{self.cache_folder}/source_16k.wav"

        # Extract muted video
        if not Path(self.novoice_mp4).exists():
            runffmpeg([
                "-y", "-i", self.video_file,
                "-an", "-c:v", "copy",
                self.novoice_mp4,
            ])

        # Extract and convert audio to 16kHz mono WAV
        if not Path(self.source_wav).exists():
            raw_audio = f"{self.cache_folder}/source_raw.wav"
            runffmpeg([
                "-y", "-i", self.video_file,
                "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le",
                raw_audio,
            ])
            if Path(raw_audio).exists():
                shutil.move(raw_audio, self.source_wav)

        # Get video duration
        self.total_video_duration_ms = int(get_video_duration(self.novoice_mp4))
        logger.info(
            f"[Pipeline] Video duration: {self.total_video_duration_ms}ms"
        )

    def _detect_language(self) -> None:
        """Use Faster-Whisper for language identification only."""
        lid = FastWhisperLID(
            audio_file=self.source_wav,
            model_name=params.get('model_name', 'large-v3-turbo'),
            is_cuda=settings.get('cuda', False),
            uuid=self.uuid,
        )

        lang_code, confidence = lid.detect()
        self.detected_language = lang_code

        self.signal(
            text=f"[Pipeline] Detected language: {lang_code} ({confidence:.1%})"
        )

    def _transcribe(self) -> None:
        """Use CapCut STT to create the golden timeline."""
        from videotrans.recognition._capcut_stt import CapCutSTT

        capcut_lang = map_lang_code(
            self.detected_language,
            backend=params.get('capcut_stt_backend', 'volcengine'),
        )

        stt = CapCutSTT(
            audio_file=self.source_wav,
            detect_language=capcut_lang,
            uuid=self.uuid,
            cache_folder=self.cache_folder,
            is_cuda=settings.get('cuda', False),
        )

        srt_items = stt.run()
        if not srt_items:
            raise RuntimeError("[Pipeline] CapCut STT returned no results")

        # Convert SrtItem list to PipelineSegment list
        self.segments = []
        for item in srt_items:
            seg = PipelineSegment(
                seg_id=item['line'],
                original_text=item['text'],
                start_time=item['start_time'],
                end_time=item['end_time'],
                duration_ms=item['end_time'] - item['start_time'],
                language_code=self.detected_language,
            )
            self.segments.append(seg)

        # Save source SRT
        source_srt = f"{self.output_dir}/{self.detected_language}.srt"
        srt_content = "\n\n".join(
            f"{s.seg_id}\n"
            f"{ms_to_time_string(ms=s.start_time)} --> "
            f"{ms_to_time_string(ms=s.end_time)}\n"
            f"{s.original_text}"
            for s in self.segments
        )
        Path(source_srt).write_text(srt_content, encoding="utf-8")

        self.signal(
            text=f"[Pipeline] Transcribed {len(self.segments)} segments"
        )

    def _resolve_overlaps(self) -> None:
        """Compute effective boundaries to prevent audio overlap."""
        self.segments = resolve_overlaps(
            self.segments, self.total_video_duration_ms
        )

        overlap_count = sum(
            1 for s in self.segments
            if s.target_end < s.end_time
        )
        if overlap_count > 0:
            self.signal(
                text=f"[Pipeline] Resolved {overlap_count} overlapping segments"
            )

    def _translate(self) -> None:
        """Translate all segments via DeepSeek with duration hints."""
        translator = DeepSeekDurationTranslator(uuid=self.uuid)
        self.segments = translator.translate_segments(self.segments)

        # Validate
        is_valid, errors = TranslationValidator.validate_segment_count(
            self.segments
        )
        if not is_valid:
            logger.warning(
                f"[Pipeline] Translation validation warnings: {errors}"
            )

        # Save target SRT
        target_srt = f"{self.output_dir}/vi.srt"
        srt_content = "\n\n".join(
            f"{s.seg_id}\n"
            f"{ms_to_time_string(ms=s.start_time)} --> "
            f"{ms_to_time_string(ms=s.end_time)}\n"
            f"{s.translated_text}"
            for s in self.segments
            if s.translated_text.strip()
        )
        Path(target_srt).write_text(srt_content, encoding="utf-8")

        self.signal(
            text=f"[Pipeline] Translated {len(self.segments)} segments"
        )

    def _synthesize_and_align(self) -> None:
        """Generate TTS per segment, then align with rewrite loop."""
        voice = params.get('doubao_tts_voice', '')
        translator = DeepSeekDurationTranslator(uuid=self.uuid)
        tts_cache = f"{self.cache_folder}/tts_segments"

        total = len(self.segments)

        for i, seg in enumerate(self.segments):
            if self._exit():
                return

            if not seg.translated_text.strip():
                logger.warning(f"[Pipeline] seg {seg.seg_id}: no translation, skipping TTS")
                continue

            self.signal(
                text=f"[Pipeline] TTS+Align: segment {i + 1}/{total}"
            )

            # Generate TTS
            seg = CapCutTTS.synthesize_segment(
                seg=seg,
                cache_folder=tts_cache,
                voice=voice,
                language="vi",
            )

            # Align (with rewrite loop if needed)
            def shorten_fn(s, target_ms):
                return translator.shorten_segment(s, target_ms)

            def tts_fn(s):
                return CapCutTTS.synthesize_segment(
                    seg=s, cache_folder=tts_cache, voice=voice, language="vi"
                )

            seg = align_segment(
                seg,
                deepseek_shorten_fn=shorten_fn,
                tts_generate_fn=tts_fn,
            )

            self.segments[i] = seg

    def _assemble_voice_track(self) -> None:
        """Build complete voice track from aligned segments."""
        self.voice_track_file = f"{self.cache_folder}/complete_voice_track.wav"

        assemble_voice_track(
            segments=self.segments,
            total_duration_ms=self.total_video_duration_ms,
            output_file=self.voice_track_file,
        )

    def _final_mux(self, video_name: str) -> str:
        """Combine muted video + voice track into final output."""
        final_video = f"{self.output_dir}/{video_name}.mp4"

        # Convert voice track to AAC for embedding
        voice_m4a = f"{self.cache_folder}/voice_track.m4a"
        runffmpeg([
            "-y",
            "-i", self.voice_track_file,
            "-ac", "2", "-b:a", "128k", "-c:a", "aac",
            voice_m4a,
        ])

        # Mux video + audio
        cmd = [
            "-y",
            "-i", self.novoice_mp4,
            "-i", voice_m4a,
            "-map", "0:v",
            "-map", "1:a",
            "-c:v", "copy",
            "-c:a", "copy",
            "-movflags", "+faststart",
            "-shortest",
            final_video,
        ]

        # Check for Vietnamese subtitles to embed
        target_srt = f"{self.output_dir}/vi.srt"
        if Path(target_srt).exists():
            # Soft subtitles (mov_text)
            cmd = [
                "-y",
                "-i", self.novoice_mp4,
                "-i", voice_m4a,
                "-i", target_srt,
                "-map", "0:v",
                "-map", "1:a",
                "-map", "2:s",
                "-c:v", "copy",
                "-c:a", "copy",
                "-c:s", "mov_text",
                "-metadata:s:s:0", "language=vie",
                "-movflags", "+faststart",
                "-shortest",
                final_video,
            ]

        runffmpeg(cmd)

        if not Path(final_video).exists():
            raise RuntimeError(f"[Pipeline] Final mux failed: {final_video}")

        logger.info(f"[Pipeline] Final video: {final_video}")
        return final_video
