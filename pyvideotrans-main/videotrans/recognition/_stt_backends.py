# -*- coding: utf-8 -*-
"""
STT Backend Adapters for the Custom Pipeline.

Provides an abstract STTBackend interface and concrete implementations:
- VolcEngineBigASRBackend: ByteDance VolcEngine BigASR API (initial implementation)
- CapCutWebBackend: CapCut Web/App API (stub for future)

The pipeline-facing provider (CapCutSTT) delegates to whichever backend is
selected by configuration, without knowing the backend's API details.
"""
import json
import uuid as uuid_module
from abc import ABC, abstractmethod
from typing import List, Optional

import requests

try:
    from videotrans.configure.config import params, logger
except Exception:
    import logging
    params = {}
    logger = logging.getLogger("CustomPipeline")
from videotrans.configure.base import BaseCon


class STTBackend(ABC):
    """Abstract base class for STT backends."""

    @abstractmethod
    def transcribe(self, audio_file: str, language_code: str) -> List[dict]:
        """
        Transcribe audio to text with timestamps.

        Args:
            audio_file: Path to audio file (16kHz WAV preferred).
            language_code: Language hint for recognition.

        Returns:
            List of dicts, each with at minimum:
                {"text": str, "start_time": int_ms, "end_time": int_ms}
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable backend name for logging/UI."""
        ...


class VolcEngineBigASRBackend(STTBackend):
    """
    ByteDance VolcEngine BigASR Flash API.

    Reuses the logic from videotrans/recognition/_zijiemodel.py but
    structured as a pluggable backend adapter.

    Credentials (from params):
        volcengine_stt_app_id
        volcengine_stt_access_key
        volcengine_stt_resource_id
        volcengine_stt_api_url
    """

    ERROR_CODES = {
        "20000003": "Silent audio — no speech detected",
        "45000001": "Invalid request parameters",
        "45000002": "Empty audio",
        "45000151": "Incorrect audio format",
        "55000031": "Server busy",
    }

    def __init__(self):
        self.app_id = params.get('volcengine_stt_app_id', '')
        self.access_key = params.get('volcengine_stt_access_key', '')
        self.resource_id = params.get(
            'volcengine_stt_resource_id', 'volc.bigasr.auc_turbo'
        )
        self.api_url = params.get(
            'volcengine_stt_api_url',
            'https://openspeech.bytedance.com/api/v3/auc/bigmodel/recognize/flash'
        )

    @property
    def name(self) -> str:
        return "VolcEngine BigASR"

    def transcribe(self, audio_file: str, language_code: str) -> List[dict]:
        if not self.app_id or not self.access_key:
            raise ValueError(
                f"[{self.name}] Missing credentials. "
                "Set volcengine_stt_app_id and volcengine_stt_access_key in settings."
            )

        task_id = str(uuid_module.uuid4())

        headers = {
            "X-Api-App-Key": self.app_id,
            "X-Api-Access-Key": self.access_key,
            "X-Api-Resource-Id": self.resource_id,
            "X-Api-Request-Id": task_id,
            "X-Api-Sequence": "-1",
        }

        # Read audio and encode to base64
        import base64
        from pathlib import Path
        audio_data = Path(audio_file).read_bytes()
        audio_b64 = base64.b64encode(audio_data).decode("utf-8")

        request_body = {
            "user": {"uid": self.app_id},
            "audio": {"data": audio_b64},
            "request": {
                "model_name": "bigmodel",
                "model_version": "400",
                "enable_itn": True,
                "enable_punc": True,
                "enable_ddc": True,
                "show_utterances": True,
                "enable_speaker_info": True,
            },
        }

        logger.info(f"[{self.name}] Sending {len(audio_data)} bytes to {self.api_url}")
        response = requests.post(
            self.api_url, json=request_body, headers=headers, timeout=300
        )
        response.raise_for_status()

        code = response.headers.get("X-Api-Status-Code")
        if not code:
            raise RuntimeError(
                f"[{self.name}] No status code in response headers: "
                f"{response.text[:500]}"
            )

        if str(code) != "20000000":
            error_msg = self.ERROR_CODES.get(str(code), f"Unknown error code: {code}")
            raise RuntimeError(f"[{self.name}] API error: {error_msg}")

        res = response.json()
        utterances = res.get("result", {}).get("utterances")
        if not utterances:
            raise RuntimeError(
                f"[{self.name}] No utterances in response: {json.dumps(res)[:500]}"
            )

        # Normalize to standard format
        results = []
        for utt in utterances:
            text = utt.get("text", "").strip()
            if not text:
                continue
            results.append({
                "text": text,
                "start_time": utt["start_time"],
                "end_time": utt["end_time"],
                "speaker": utt.get("additions", {}).get("speaker", 0),
            })

        logger.info(f"[{self.name}] Transcribed {len(results)} utterances")
        return results


class CapCutWebBackend(STTBackend):
    """
    CapCut Web/App API — stub for future implementation.

    When a CapCut Web API becomes available or a reverse-engineered wrapper
    is created, implement the transcribe() method here.
    """

    def __init__(self):
        self.api_key = params.get('capcut_web_stt_api_key', '')
        self.api_url = params.get('capcut_web_stt_api_url', '')

    @property
    def name(self) -> str:
        return "CapCut Web"

    def transcribe(self, audio_file: str, language_code: str) -> List[dict]:
        raise NotImplementedError(
            f"[{self.name}] CapCut Web STT backend is not yet implemented. "
            "Please use 'volcengine' backend."
        )


class STTBackendFactory:
    """Factory for creating STT backend instances based on configuration."""

    _BACKENDS = {
        "volcengine": VolcEngineBigASRBackend,
        "capcut_web": CapCutWebBackend,
    }

    @classmethod
    def create(cls, backend_type: str) -> STTBackend:
        """
        Create an STT backend instance.

        Args:
            backend_type: One of "volcengine", "capcut_web".

        Returns:
            An STTBackend instance.

        Raises:
            ValueError: If backend_type is not recognized.
        """
        backend_cls = cls._BACKENDS.get(backend_type)
        if backend_cls is None:
            raise ValueError(
                f"Unknown STT backend: '{backend_type}'. "
                f"Available: {list(cls._BACKENDS.keys())}"
            )
        logger.info(f"[STTBackendFactory] Creating backend: {backend_type}")
        return backend_cls()

    @classmethod
    def available_backends(cls) -> List[str]:
        """Return list of registered backend type names."""
        return list(cls._BACKENDS.keys())
