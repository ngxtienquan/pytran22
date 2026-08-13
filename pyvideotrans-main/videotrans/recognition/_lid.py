# -*- coding: utf-8 -*-
"""
Faster-Whisper Language Identification (LID) — detection only, no transcription.

This module uses faster-whisper's detect_language() API to identify the spoken
language of an audio file. It does NOT produce any subtitles or timestamps.

Output: (language_code: str, confidence: float)
"""
import time
from dataclasses import dataclass
from pathlib import Path

from videotrans.configure.config import settings, ROOT_DIR, logger
from videotrans.configure import config
from videotrans.configure.base import BaseCon
from videotrans.configure.contants import FASTER_MODELS_DICT
from videotrans.util.help_down import check_and_down_hf


def _detect_language_in_process(
    audio_file: str,
    model_name: str,
    is_cuda: bool,
    logs_file: str,
) -> dict:
    """
    Runs in a subprocess via BaseCon._new_process().
    Returns {"language": "en", "confidence": 0.95}.
    """
    from faster_whisper import WhisperModel

    device = "cuda" if is_cuda else "cpu"
    compute_type = settings.get('cuda_com_type', 'float16') if is_cuda else "int8"

    # Resolve model path
    if model_name in FASTER_MODELS_DICT:
        repo_id = FASTER_MODELS_DICT[model_name]
    else:
        repo_id = model_name

    local_dir = f'{ROOT_DIR}/models/models--{repo_id.replace("/", "--")}'

    model = WhisperModel(
        local_dir if Path(local_dir).is_dir() else repo_id,
        device=device,
        compute_type=compute_type
    )

    # detect_language returns (language_code, language_probability, all_probs)
    # Only first 30 seconds of audio are used for detection
    segments, info = model.transcribe(
        audio_file,
        beam_size=1,
        best_of=1,
        without_timestamps=True,
    )
    # We don't consume segments — we only need info.language and info.language_probability
    language = info.language
    confidence = info.language_probability

    logger.info(f"[LID] Detected language: {language} (confidence: {confidence:.4f})")

    return {"language": language, "confidence": confidence}


@dataclass
class FastWhisperLID(BaseCon):
    """
    Faster-Whisper Language Identification.
    Uses only the language detection capability — no transcription.

    Usage:
        lid = FastWhisperLID(audio_file="path/to/audio.wav")
        lang_code, confidence = lid.detect()
    """
    audio_file: str = ""
    model_name: str = "large-v3-turbo"
    is_cuda: bool = False
    uuid: str = ""

    def __post_init__(self):
        super().__post_init__()
        if self.model_name in FASTER_MODELS_DICT:
            repo_id = FASTER_MODELS_DICT[self.model_name]
        else:
            repo_id = self.model_name
        self.local_dir = f'{ROOT_DIR}/models/models--{repo_id.replace("/", "--")}'

    def detect(self) -> tuple:
        """
        Detect the language of the audio file.

        Returns:
            (language_code, confidence): e.g. ("en", 0.95)
            language_code is ISO 639-1 (2-letter).
        """
        self.signal(text="[LID] Detecting audio language...")

        # Download model if needed
        if self.model_name in FASTER_MODELS_DICT:
            repo_id = FASTER_MODELS_DICT[self.model_name]
        else:
            repo_id = self.model_name
        check_and_down_hf(
            self.model_name, repo_id, self.local_dir,
            callback=self._process_callback
        )

        logs_file = f'{config.TEMP_DIR}/{self.uuid or "lid"}/lid-{time.time()}.log'
        Path(logs_file).parent.mkdir(parents=True, exist_ok=True)

        kwargs = {
            "audio_file": self.audio_file,
            "model_name": self.model_name,
            "is_cuda": self.is_cuda,
            "logs_file": logs_file,
        }

        result = self._new_process(
            callback=_detect_language_in_process,
            title="[LID] Language Detection",
            is_cuda=self.is_cuda,
            kwargs=kwargs
        )

        lang_code = result.get("language", "en")
        confidence = result.get("confidence", 0.0)

        self.signal(text=f"[LID] Detected: {lang_code} ({confidence:.2%})")
        logger.info(f"[LID] Result: language={lang_code}, confidence={confidence:.4f}")

        return lang_code, confidence
