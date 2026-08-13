# -*- coding: utf-8 -*-
"""
CapCut STT — Pipeline-facing Speech-to-Text provider.

This is the ONLY source of subtitles and timestamps (golden timeline) for the
custom pipeline. It delegates to a configurable backend adapter (VolcEngine,
CapCut Web, etc.) without knowing the backend's API details.

The pipeline calls CapCutSTT.run() → receives List[SrtItem] with immutable timestamps.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

from videotrans.configure.config import params, logger
from videotrans.recognition._base import BaseRecogn
from videotrans.recognition._stt_backends import STTBackendFactory
from videotrans.task.taskcfg import SrtItem
from videotrans.util.help_srt import ms_to_time_string


@dataclass
class CapCutSTT(BaseRecogn):
    """
    Pipeline STT Provider.

    Delegates to the configured backend (VolcEngine BigASR, CapCut Web, etc.).
    The backend is selected by params['capcut_stt_backend'].

    This class:
    1. Initializes the selected backend via STTBackendFactory.
    2. Passes audio_file + language_code to backend.transcribe().
    3. Normalizes the backend response into standard SrtItem format.
    4. Optionally saves speaker info for downstream use.
    """

    def __post_init__(self):
        super().__post_init__()
        backend_type = params.get('capcut_stt_backend', 'volcengine')
        self.backend = STTBackendFactory.create(backend_type)
        logger.info(
            f"[CapCutSTT] Initialized with backend: {self.backend.name} "
            f"(type={backend_type})"
        )

    def _exec(self) -> Union[List[SrtItem], None]:
        """
        Execute speech-to-text via the configured backend.

        Returns:
            List[SrtItem] — the golden timeline for the pipeline.
        """
        if self._exit():
            return None

        self.signal(text=f"[CapCutSTT] Transcribing via {self.backend.name}...")

        # Delegate to backend
        raw_results = self.backend.transcribe(
            audio_file=self.audio_file,
            language_code=self.detect_language or "auto",
        )

        if not raw_results:
            return None

        # Normalize to SrtItem list
        srt_list = self._normalize(raw_results)

        # Save speaker info if available
        speakers = [r.get("speaker") for r in raw_results if r.get("speaker") is not None]
        if speakers and self.cache_folder:
            speaker_list = [f"spk{s}" for s in speakers]
            speaker_file = f"{self.cache_folder}/speaker.json"
            Path(speaker_file).write_text(
                json.dumps(speaker_list), encoding="utf-8"
            )
            logger.debug(f"[CapCutSTT] Saved {len(speaker_list)} speaker labels")

        # Send to UI for display
        srt_strings = "\n\n".join(
            f"{it['line']}\n{it['startraw']} --> {it['endraw']}\n{it['text']}"
            for it in srt_list
        )
        self.signal(text=srt_strings, type="replace_subtitle")

        self.signal(
            text=f"[CapCutSTT] Transcribed {len(srt_list)} segments "
                 f"via {self.backend.name}"
        )
        return srt_list

    def _normalize(self, raw_results: list) -> List[SrtItem]:
        """
        Convert backend-specific response dicts to standard SrtItem list.

        Each raw_result dict must have at minimum:
            {"text": str, "start_time": int_ms, "end_time": int_ms}
        """
        srt_list = []

        for item in raw_results:
            text = item.get("text", "").strip()
            if not text:
                continue

            start_ms = int(item["start_time"])
            end_ms = int(item["end_time"])

            # Skip invalid entries
            if end_ms <= start_ms:
                logger.warning(
                    f"[CapCutSTT] Skipping invalid segment: "
                    f"start={start_ms}ms end={end_ms}ms text='{text[:50]}'"
                )
                continue

            startraw = ms_to_time_string(ms=start_ms)
            endraw = ms_to_time_string(ms=end_ms)

            srt_list.append(SrtItem(
                line=len(srt_list) + 1,
                text=text,
                start_time=start_ms,
                end_time=end_ms,
                startraw=startraw,
                endraw=endraw,
                time=f"{startraw} --> {endraw}",
            ))

        logger.info(f"[CapCutSTT] Normalized {len(srt_list)} SRT items")
        return srt_list
