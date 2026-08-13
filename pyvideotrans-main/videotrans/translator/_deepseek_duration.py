# -*- coding: utf-8 -*-
"""
DeepSeek Duration-Aware Translation for the Custom Pipeline.

Sends subtitle segments to DeepSeek with duration metadata so translations
are concise enough for TTS to fit within each segment's time slot.

The syllable-per-second estimate is a PRE-TTS HEURISTIC ONLY.
The actual source of truth for duration fitting is always the measured
TTS audio duration (actual_audio_duration_ms).
"""
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Union

from openai import OpenAI, APIConnectionError, AuthenticationError, BadRequestError
from tenacity import (
    retry, retry_if_not_exception_type, stop_after_attempt,
    wait_fixed, before_log, after_log
)

from videotrans.configure.config import params, settings, logger, ROOT_DIR
from videotrans.configure.excepts import NO_RETRY_EXCEPT, StopTask, TranslateSrtError
from videotrans.configure.base import BaseCon
from videotrans.task._pipeline_segment import PipelineSegment


# System prompt template for duration-aware Vietnamese translation
TRANSLATE_SYSTEM_PROMPT = """You are a professional subtitle translator for video dubbing. Translate the following subtitle segments to natural, spoken Vietnamese.

RULES:
1. Translate naturally — use spoken Vietnamese suitable for text-to-speech, not formal written Vietnamese.
2. Preserve the original meaning faithfully.
3. The translated text for each segment MUST be concise enough to be spoken within the given duration_ms.
   - Guideline: Vietnamese speech ≈ {syllables_per_sec} syllables per second.
   - A segment with duration_ms=2500 should have roughly ≤{example_max_syllables} syllables.
   - This is an estimate; keep translations compact rather than verbose.
4. Do NOT change seg_id.
5. Do NOT change start/end timestamps.
6. Do NOT add or remove segments.
7. Do NOT split or merge segments.
8. Return ONLY a JSON array with the same structure, adding a "translated" field.

OUTPUT FORMAT (JSON array only, no markdown, no explanation):
[
  {{"seg_id": 1, "translated": "Xin chào mọi người"}},
  {{"seg_id": 2, "translated": "Chào mừng đến với chương trình"}}
]"""

# Shortened prompt for rewrite/shorten pass
SHORTEN_SYSTEM_PROMPT = """You are a subtitle editor. The following Vietnamese translations are too long to be spoken within their time slots.

Shorten each translation while preserving meaning. Use fewer words, simpler phrasing.
Target: each segment must be speakable within its duration_ms at ~{syllables_per_sec} syllables/second.

Return ONLY a JSON array with the same format:
[
  {{"seg_id": 1, "translated": "shorter Vietnamese text"}}
]"""


@dataclass
class DeepSeekDurationTranslator(BaseCon):
    """
    Duration-aware batch translator using DeepSeek API.

    Sends segments with timing metadata to DeepSeek, requesting translations
    that fit within each segment's duration.
    """
    uuid: str = ""
    batch_size: int = 20
    syllables_per_sec: float = 4.5

    # DeepSeek config
    api_key: str = field(init=False, default="")
    api_url: str = field(init=False, default="")
    model_name: str = field(init=False, default="")
    max_tokens: int = field(init=False, default=65536)

    def __post_init__(self):
        super().__post_init__()
        self.api_key = params.get('deepseek_key', '')
        self.api_url = 'https://api.deepseek.com/v1/'
        self.model_name = params.get('deepseek_model', 'deepseek-v4-flash')
        self.max_tokens = int(params.get('deepseek_max_token', 65536))
        self.batch_size = int(params.get('custom_pipeline_batch_size', 20))
        self.syllables_per_sec = float(
            params.get('custom_pipeline_syllables_per_sec', 4.5)
        )

    def translate_segments(
        self, segments: List[PipelineSegment]
    ) -> List[PipelineSegment]:
        """
        Translate all segments in batches. Returns segments with translated_text set.
        """
        if not self.api_key:
            raise StopTask(
                "[DeepSeek] Missing API key. Set deepseek_key in settings."
            )

        self.signal(text=f"[DeepSeek] Translating {len(segments)} segments...")

        for batch_start in range(0, len(segments), self.batch_size):
            if self._exit():
                return segments

            batch = segments[batch_start:batch_start + self.batch_size]
            batch_num = batch_start // self.batch_size + 1
            total_batches = (len(segments) + self.batch_size - 1) // self.batch_size

            self.signal(
                text=f"[DeepSeek] Translating batch {batch_num}/{total_batches} "
                     f"({len(batch)} segments)..."
            )

            translated = self._translate_batch(batch)

            # Apply translations back to segments
            seg_map = {s.seg_id: s for s in batch}
            for item in translated:
                seg_id = item.get("seg_id")
                if seg_id in seg_map:
                    seg_map[seg_id].translated_text = item.get("translated", "")

        # Log any untranslated segments
        untranslated = [s for s in segments if not s.translated_text.strip()]
        if untranslated:
            logger.warning(
                f"[DeepSeek] {len(untranslated)} segments have empty translations: "
                f"{[s.seg_id for s in untranslated]}"
            )

        return segments

    @retry(
        retry=retry_if_not_exception_type(NO_RETRY_EXCEPT),
        stop=stop_after_attempt(3),
        wait=wait_fixed(2),
        before=before_log(logger, logging.INFO),
        after=after_log(logger, logging.INFO),
    )
    def _translate_batch(self, batch: List[PipelineSegment]) -> List[dict]:
        """Translate a single batch of segments. Returns list of {seg_id, translated}."""
        example_max = int(2.5 * self.syllables_per_sec)
        system_prompt = TRANSLATE_SYSTEM_PROMPT.format(
            syllables_per_sec=self.syllables_per_sec,
            example_max_syllables=example_max,
        )

        # Build input payload
        input_data = [
            {
                "seg_id": seg.seg_id,
                "text": seg.original_text,
                "start": seg.start_time,
                "end": seg.end_time,
                "duration_ms": seg.target_duration_ms or seg.duration_ms,
            }
            for seg in batch
        ]

        user_content = json.dumps(input_data, ensure_ascii=False)

        return self._call_deepseek(system_prompt, user_content, len(batch))

    def shorten_segment(
        self, seg: PipelineSegment, target_duration_ms: int
    ) -> str:
        """
        Ask DeepSeek to shorten a single segment's translation.
        Returns the shortened Vietnamese text.
        """
        system_prompt = SHORTEN_SYSTEM_PROMPT.format(
            syllables_per_sec=self.syllables_per_sec
        )

        input_data = [{
            "seg_id": seg.seg_id,
            "translated": seg.translated_text,
            "duration_ms": target_duration_ms,
        }]

        user_content = json.dumps(input_data, ensure_ascii=False)
        result = self._call_deepseek(system_prompt, user_content, 1)

        if result and result[0].get("translated"):
            return result[0]["translated"]
        return seg.translated_text  # fallback: return original if shorten fails

    def _call_deepseek(
        self, system_prompt: str, user_content: str, expected_count: int
    ) -> List[dict]:
        """Make a single DeepSeek API call and parse JSON array response."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        kwargs = {
            "model": self.model_name,
            "timeout": 300,
            "temperature": float(settings.get('aitrans_temperature', 1.0)),
            "max_tokens": self.max_tokens,
            "messages": messages,
        }

        # Enable thinking for DeepSeek if configured
        extra_body = None
        if params.get('deepseek_thinking'):
            kwargs["reasoning_effort"] = "high"
            extra_body = {"thinking": {"type": "enabled"}}

        try:
            client = OpenAI(api_key=self.api_key, base_url=self.api_url)
            response = client.chat.completions.create(**kwargs, extra_body=extra_body)
        except APIConnectionError as e:
            raise StopTask(
                f"[DeepSeek] Cannot connect to {self.api_url}: {e.message}"
            ) from e
        except (AuthenticationError, BadRequestError) as e:
            raise StopTask(
                f"[DeepSeek] Auth/Request error: "
                f"{e.body.get('message') if e.body else e.message}"
            ) from e

        if not response.choices or not response.choices[0].message.content:
            raise TranslateSrtError(f"[DeepSeek] Empty response: {response}")

        raw_text = response.choices[0].message.content.strip()

        # Remove <think>...</think> tags if present
        raw_text = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.S)

        # Extract JSON from possible markdown code fences
        json_match = re.search(r'```(?:json)?\s*(.*?)```', raw_text, re.S)
        if json_match:
            raw_text = json_match.group(1).strip()

        # Also try <TRANSLATE_TEXT> wrapper
        tag_match = re.search(
            r'<TRANSLATE_TEXT>(.*?)</TRANSLATE_TEXT>', raw_text, re.S
        )
        if tag_match:
            raw_text = tag_match.group(1).strip()

        try:
            result = json.loads(raw_text)
        except json.JSONDecodeError as e:
            logger.error(
                f"[DeepSeek] Failed to parse JSON response:\n{raw_text[:500]}"
            )
            raise TranslateSrtError(
                f"[DeepSeek] Invalid JSON in response: {e}"
            ) from e

        if not isinstance(result, list):
            raise TranslateSrtError(
                f"[DeepSeek] Expected JSON array, got {type(result).__name__}"
            )

        return result
