# -*- coding: utf-8 -*-
"""
Language code mapping: Faster-Whisper ISO 639-1 → CapCut/VolcEngine STT format.

Faster-Whisper returns ISO 639-1 two-letter codes (e.g. "en", "zh", "ja").
Different STT backends may require different language code formats.
This module provides the mapping layer.
"""
try:
    from videotrans.configure.config import logger
except Exception:
    import logging
    logger = logging.getLogger("CustomPipeline")

# Faster-Whisper ISO 639-1 → VolcEngine BigASR language codes
# VolcEngine BigASR auto-detects language, but passing a hint can improve accuracy.
# When using CapCut Web API, this mapping may need updating.
WHISPER_TO_VOLCENGINE: dict = {
    "en": "en",
    "zh": "zh",
    "ja": "ja",
    "ko": "ko",
    "fr": "fr",
    "de": "de",
    "es": "es",
    "pt": "pt",
    "ru": "ru",
    "ar": "ar",
    "hi": "hi",
    "it": "it",
    "nl": "nl",
    "pl": "pl",
    "tr": "tr",
    "vi": "vi",
    "th": "th",
    "id": "id",
    "ms": "ms",
    "uk": "uk",
    "cs": "cs",
    "ro": "ro",
    "hu": "hu",
    "el": "el",
    "sv": "sv",
    "da": "da",
    "fi": "fi",
    "no": "no",
    "he": "he",
    "bg": "bg",
    "hr": "hr",
    "sk": "sk",
    "sl": "sl",
    "sr": "sr",
    "lt": "lt",
    "lv": "lv",
    "et": "et",
    "fa": "fa",
    "ur": "ur",
    "bn": "bn",
    "ta": "ta",
    "te": "te",
    "ml": "ml",
    "mr": "mr",
    "gu": "gu",
    "kn": "kn",
    "my": "my",
    "km": "km",
    "lo": "lo",
    "ka": "ka",
    "am": "am",
    "sw": "sw",
    "af": "af",
    "cy": "cy",
    "yue": "yue",  # Cantonese
}

# CapCut Web API may use different codes — placeholder for future
WHISPER_TO_CAPCUT_WEB: dict = {
    **WHISPER_TO_VOLCENGINE,
    # Override or add CapCut-specific mappings here
}


def map_lang_code(whisper_code: str, backend: str = "volcengine") -> str:
    """
    Map a Faster-Whisper language code to the format required by the STT backend.

    Args:
        whisper_code: ISO 639-1 code from Faster-Whisper (e.g. "en", "zh").
        backend: Target backend name ("volcengine" or "capcut_web").

    Returns:
        Language code in the target backend's format.

    Raises:
        ValueError: If the language code is not supported.
    """
    code = whisper_code.lower().strip()

    if backend == "capcut_web":
        mapping = WHISPER_TO_CAPCUT_WEB
    else:
        mapping = WHISPER_TO_VOLCENGINE

    if code in mapping:
        mapped = mapping[code]
        logger.debug(f"[LangMap] {whisper_code} → {mapped} (backend={backend})")
        return mapped

    # Fallback: try first 2 chars (handles codes like "zh-cn" → "zh")
    short = code[:2]
    if short in mapping:
        mapped = mapping[short]
        logger.warning(
            f"[LangMap] Exact code '{whisper_code}' not found, "
            f"using prefix '{short}' → '{mapped}'"
        )
        return mapped

    raise ValueError(
        f"Unsupported language code '{whisper_code}' for backend '{backend}'. "
        f"Supported codes: {sorted(mapping.keys())}"
    )


def get_supported_languages(backend: str = "volcengine") -> list:
    """Return sorted list of supported language codes for a backend."""
    if backend == "capcut_web":
        return sorted(WHISPER_TO_CAPCUT_WEB.keys())
    return sorted(WHISPER_TO_VOLCENGINE.keys())
