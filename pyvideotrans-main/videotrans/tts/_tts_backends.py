# -*- coding: utf-8 -*-
"""
TTS Backend Adapters for the Custom Pipeline.

Provides an abstract TTSBackend interface and concrete implementations:
- DoubaoVolcEngineBackend: ByteDance Doubao/VolcEngine seed-tts API (initial impl)
- CapCutBackend: CapCut Web/App TTS API (stub for future)

The pipeline-facing provider (CapCutTTS) delegates to whichever backend is
selected by configuration, without knowing the backend's API details.
"""
import base64
import json
import time
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Dict, Any

import requests

try:
    from videotrans.configure.config import params, logger
except Exception:
    import logging
    params = {}
    logger = logging.getLogger("CustomPipeline")
from videotrans.util.help_role import get_doubao2_rolelist


class TTSBackend(ABC):
    """Abstract base class for TTS backends."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        voice: str,
        output_file: str,
        language: str = "vi",
        speed: float = 0.0,
        volume: float = 0.0,
        **kwargs,
    ) -> None:
        """
        Synthesize text to speech and save as WAV.

        Args:
            text: Text to synthesize.
            voice: Voice role name or ID.
            output_file: Path to write output .wav file.
            language: Language code (e.g. "vi").
            speed: Speed adjustment (-50 to 100).
            volume: Volume adjustment (-50 to 100).
        """
        ...

    @abstractmethod
    def list_voices(self, language_code: str = "vi") -> List[Dict[str, Any]]:
        """
        List available voices for a language.

        Returns:
            List of dicts: [{"voice_id": str, "name": str, "gender": str}, ...]
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable backend name for logging/UI."""
        ...


class DoubaoVolcEngineBackend(TTSBackend):
    """
    ByteDance Doubao/VolcEngine seed-tts-2.0 API.

    Reuses the logic from videotrans/tts/_doubao2.py but structured as
    a pluggable backend adapter.

    Credentials (from params):
        doubao_tts_app_id
        doubao_tts_access_token
        doubao_tts_resource_id
        doubao_tts_api_url
    """

    def __init__(self):
        self.app_id = params.get('doubao_tts_app_id', '')
        self.access_token = params.get('doubao_tts_access_token', '')
        self.resource_id = params.get('doubao_tts_resource_id', 'seed-tts-2.0')
        self.api_url = params.get(
            'doubao_tts_api_url',
            'https://openspeech.bytedance.com/api/v3/tts/unidirectional'
        )

    @property
    def name(self) -> str:
        return "Doubao/VolcEngine"

    def synthesize(
        self,
        text: str,
        voice: str,
        output_file: str,
        language: str = "vi",
        speed: float = 0.0,
        volume: float = 0.0,
        **kwargs,
    ) -> None:
        if not self.app_id or not self.access_token:
            raise ValueError(
                f"[{self.name}] Missing credentials. "
                "Set doubao_tts_app_id and doubao_tts_access_token in settings."
            )

        # Resolve voice name to Doubao role
        role = get_doubao2_rolelist(
            role_name=voice, langcode=language[:2]
        )

        headers = {
            "X-Api-App-Id": self.app_id,
            "X-Api-Access-Key": self.access_token,
            "X-Api-Resource-Id": self.resource_id,
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }

        payload = {
            "user": {"uid": f"{time.time()}"},
            "req_params": {
                "text": text,
                "speaker": role,
                "model": "seed-tts-2.0-standard",
                "audio_params": {
                    "format": "pcm",
                    "sample_rate": 48000,
                    "enable_timestamp": True,
                    "speech_rate": int(speed),
                    "loudness_rate": int(volume),
                },
                "additions": json.dumps({
                    "explicit_language": "crosslingual",
                    "enable_language_detector": "true",
                    "disable_markdown_filter": True,
                }),
            },
        }

        response = requests.post(
            self.api_url, headers=headers, json=payload, stream=True, timeout=120
        )

        if response.status_code in [400, 401, 402, 404]:
            raise ValueError(
                f"[{self.name}] Auth error (HTTP {response.status_code}). "
                "Check app_id and access_token."
            )
        if response.status_code == 403:
            raise ValueError(
                f"[{self.name}] Voice '{voice}' may require activation. "
                "Check your VolcEngine console."
            )
        response.raise_for_status()

        # Collect PCM audio data from streaming response
        audio_data = bytearray()
        for chunk in response.iter_lines(decode_unicode=True):
            if not chunk:
                continue
            data = json.loads(chunk)

            code = data.get("code", 0)
            if code == 0 and "data" in data and data["data"]:
                audio_data.extend(base64.b64decode(data["data"]))
            elif code == 20000000:
                break
            elif code > 0:
                logger.warning(f"[{self.name}] TTS chunk error: {data}")

        if not audio_data:
            raise RuntimeError(f"[{self.name}] No audio data received for: {text[:50]}")

        # Save PCM as WAV
        self._save_pcm_to_wav(audio_data, output_file)
        logger.debug(
            f"[{self.name}] Synthesized {len(audio_data)} bytes → {output_file}"
        )

    def list_voices(self, language_code: str = "vi") -> List[Dict[str, Any]]:
        """
        List available Doubao/VolcEngine voices.

        Note: The Doubao API doesn't have a dedicated voice listing endpoint.
        This returns a curated list of known Vietnamese-capable voices.
        """
        # Known seed-tts-2.0 voices that support Vietnamese / crosslingual
        known_voices = [
            {"voice_id": "Vivi 2.0", "name": "Vivi 2.0", "gender": "female"},
            {"voice_id": "Luca 2.0", "name": "Luca 2.0", "gender": "male"},
            {"voice_id": "Dora 2.0", "name": "Dora 2.0", "gender": "female"},
            {"voice_id": "Felix 2.0", "name": "Felix 2.0", "gender": "male"},
            {"voice_id": "Tom 2.0", "name": "Tom 2.0", "gender": "male"},
        ]
        return known_voices

    @staticmethod
    def _save_pcm_to_wav(
        audio_data: bytes,
        output_file: str,
        channels: int = 1,
        sample_rate: int = 48000,
        sample_width: int = 2,
    ) -> None:
        """Save raw PCM data as a WAV file."""
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        if not output_file.lower().endswith('.wav'):
            output_file += '.wav'
        with wave.open(output_file, 'wb') as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_data)


class CapCutBackend(TTSBackend):
    """
    CapCut Web/App TTS — stub for future implementation.

    When a CapCut TTS API becomes available, implement here.
    """

    def __init__(self):
        self.api_key = params.get('capcut_web_tts_api_key', '')
        self.api_url = params.get('capcut_web_tts_api_url', '')

    @property
    def name(self) -> str:
        return "CapCut Web"

    def synthesize(
        self,
        text: str,
        voice: str,
        output_file: str,
        language: str = "vi",
        speed: float = 0.0,
        volume: float = 0.0,
        **kwargs,
    ) -> None:
        raise NotImplementedError(
            f"[{self.name}] CapCut Web TTS backend is not yet implemented. "
            "Please use 'doubao_volcengine' backend."
        )

    def list_voices(self, language_code: str = "vi") -> List[Dict[str, Any]]:
        raise NotImplementedError(
            f"[{self.name}] Voice listing not available for CapCut Web backend."
        )


class TTSBackendFactory:
    """Factory for creating TTS backend instances based on configuration."""

    _BACKENDS = {
        "doubao_volcengine": DoubaoVolcEngineBackend,
        "capcut": CapCutBackend,
    }

    @classmethod
    def create(cls, backend_type: str) -> TTSBackend:
        """
        Create a TTS backend instance.

        Args:
            backend_type: One of "doubao_volcengine", "capcut".

        Returns:
            A TTSBackend instance.

        Raises:
            ValueError: If backend_type is not recognized.
        """
        backend_cls = cls._BACKENDS.get(backend_type)
        if backend_cls is None:
            raise ValueError(
                f"Unknown TTS backend: '{backend_type}'. "
                f"Available: {list(cls._BACKENDS.keys())}"
            )
        logger.info(f"[TTSBackendFactory] Creating backend: {backend_type}")
        return backend_cls()

    @classmethod
    def available_backends(cls) -> List[str]:
        """Return list of registered backend type names."""
        return list(cls._BACKENDS.keys())
