# -*- coding: utf-8 -*-
"""
CapCut TTS — Pipeline-facing Text-to-Speech provider.

Generates ONE audio file per segment (not one long audio).
Delegates to a configurable backend adapter (Doubao/VolcEngine, CapCut Web, etc.).
Measures actual audio duration after generation.
Voice is NOT hard-coded — read from configuration.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

from pydub import AudioSegment

from videotrans.configure.config import params, logger
from videotrans.configure import config
from videotrans.tts._base import BaseTTS
from videotrans.tts._tts_backends import TTSBackendFactory, TTSBackend
from videotrans.task._pipeline_segment import PipelineSegment
from videotrans.util.help_misc import vail_file


@dataclass
class CapCutTTS(BaseTTS):
    """
    Pipeline TTS Provider.

    Delegates to the configured backend (Doubao/VolcEngine, CapCut Web, etc.).
    The backend is selected by params['capcut_tts_backend'].

    Key behaviors:
    - Generates one .wav file per segment.
    - Measures actual audio duration after generation.
    - Voice role from params['doubao_tts_voice'] (not hard-coded).
    """

    def __post_init__(self):
        super().__post_init__()
        backend_type = params.get('capcut_tts_backend', 'doubao_volcengine')
        self.backend = TTSBackendFactory.create(backend_type)
        self.voice = params.get('doubao_tts_voice', '')
        logger.info(
            f"[CapCutTTS] Initialized with backend: {self.backend.name} "
            f"(type={backend_type}), voice={self.voice}"
        )

    def _exec(self) -> None:
        """
        Generate TTS audio for all items in queue_tts.
        This is called by BaseTTS.run() as the standard execution path.
        """
        for idx, item in enumerate(self.queue_tts):
            if self._exit():
                return

            if vail_file(item.get('filename')):
                # Already generated (cached)
                continue

            text = item.get('text', '').strip()
            if not text:
                continue

            voice = item.get('role', self.voice)
            output_file = item['filename']

            self.signal(
                text=f"[CapCutTTS] {self.backend.name}: "
                     f"segment {idx + 1}/{self.len} ({len(text)} chars)"
            )

            try:
                self.backend.synthesize(
                    text=text,
                    voice=voice,
                    output_file=output_file,
                    language=self.language or "vi",
                    speed=float(getattr(self, 'speed', 0)),
                    volume=float(getattr(self, 'volume', 0)),
                )
            except Exception as e:
                logger.error(
                    f"[CapCutTTS] Failed to synthesize segment {idx + 1}: {e}"
                )
                raise

    @classmethod
    def synthesize_segment(
        cls,
        seg: PipelineSegment,
        cache_folder: str,
        voice: str = "",
        language: str = "vi",
    ) -> PipelineSegment:
        """
        Synthesize TTS for a single PipelineSegment.

        This is the method used by the CustomPipeline (not the standard
        BaseTTS queue_tts flow). It generates audio and measures duration.

        Args:
            seg: PipelineSegment with translated_text set.
            cache_folder: Directory to write .wav files.
            voice: Voice role name/ID. Falls back to config if empty.
            language: Language code (default "vi").

        Returns:
            Same segment with audio_file and initial/final_tts_duration_ms set.
        """
        if not voice:
            voice = params.get('doubao_tts_voice', '')
        if not voice:
            raise ValueError(
                "[CapCutTTS] No voice configured. "
                "Set doubao_tts_voice in settings."
            )

        backend_type = params.get('capcut_tts_backend', 'doubao_volcengine')
        backend = TTSBackendFactory.create(backend_type)

        output_file = str(
            Path(cache_folder) / f"segment_{seg.seg_id:04d}.wav"
        )
        Path(cache_folder).mkdir(parents=True, exist_ok=True)

        backend.synthesize(
            text=seg.translated_text,
            voice=voice,
            output_file=output_file,
            language=language,
        )

        seg.audio_file = output_file

        # Measure actual duration — this is the SOURCE OF TRUTH
        duration_ms = measure_audio_duration(output_file)
        seg.final_tts_duration_ms = duration_ms

        # Set initial_tts_duration_ms only on first TTS attempt
        if seg.initial_tts_duration_ms == 0:
            seg.initial_tts_duration_ms = duration_ms

        logger.debug(
            f"[CapCutTTS] seg {seg.seg_id}: "
            f"TTS duration={duration_ms}ms, "
            f"target_slot={seg.target_duration_ms}ms, "
            f"text='{seg.translated_text[:40]}...'"
        )

        return seg

    @classmethod
    def list_available_voices(
        cls, language_code: str = "vi"
    ) -> List[Dict[str, Any]]:
        """
        List available voices for the configured backend.

        Returns:
            List of voice dicts: [{"voice_id": str, "name": str, ...}, ...]
        """
        backend_type = params.get('capcut_tts_backend', 'doubao_volcengine')
        backend = TTSBackendFactory.create(backend_type)
        return backend.list_voices(language_code)


def measure_audio_duration(audio_file: str) -> int:
    """
    Measure the duration of a WAV audio file in milliseconds.
    This is the ACTUAL SOURCE OF TRUTH for duration fitting.

    Args:
        audio_file: Path to .wav file.

    Returns:
        Duration in milliseconds.
    """
    if not Path(audio_file).exists():
        logger.error(f"[measure_audio_duration] File not found: {audio_file}")
        return 0

    audio = AudioSegment.from_wav(audio_file)
    return len(audio)
