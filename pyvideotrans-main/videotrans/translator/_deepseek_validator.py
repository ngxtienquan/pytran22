# -*- coding: utf-8 -*-
"""
Post-translation validator for the DeepSeek duration-aware translator.

Performs STRUCTURAL validation only (pre-TTS). Duration validation
happens AFTER TTS generates audio and actual_audio_duration_ms is measured.

Checks:
- Valid JSON array response
- All seg_id values present (1:1 mapping)
- No extra or missing segments
- translated field non-empty for each segment
- Timestamps not tampered (auto-restored from golden timeline)
"""
from typing import List, Optional, Tuple

from videotrans.configure.config import logger
from videotrans.task._pipeline_segment import PipelineSegment


class TranslationValidator:
    """
    Validates DeepSeek translation output against the golden segment list.
    """

    @staticmethod
    def validate_batch(
        segments: List[PipelineSegment],
        translated: List[dict],
    ) -> Tuple[bool, List[str]]:
        """
        Validate a batch of translated results against source segments.

        Args:
            segments: Original PipelineSegments for this batch.
            translated: DeepSeek response as list of {"seg_id": int, "translated": str}.

        Returns:
            (is_valid, errors): True if all checks pass, list of error descriptions.
        """
        errors = []
        expected_ids = {s.seg_id for s in segments}

        # Check: response is a list
        if not isinstance(translated, list):
            errors.append(f"Response is not a list: {type(translated).__name__}")
            return False, errors

        # Collect returned IDs
        returned_ids = set()
        for item in translated:
            if not isinstance(item, dict):
                errors.append(f"Item is not a dict: {type(item).__name__}")
                continue

            seg_id = item.get("seg_id")
            if seg_id is None:
                errors.append(f"Item missing seg_id: {item}")
                continue

            try:
                seg_id = int(seg_id)
            except (ValueError, TypeError):
                errors.append(f"Invalid seg_id type: {seg_id}")
                continue

            returned_ids.add(seg_id)

        # Check: no missing segments
        missing = expected_ids - returned_ids
        if missing:
            errors.append(f"Missing seg_ids in response: {sorted(missing)}")

        # Check: no extra segments
        extra = returned_ids - expected_ids
        if extra:
            errors.append(f"Unexpected seg_ids in response: {sorted(extra)}")

        # Check: translated text is non-empty for each expected segment
        seg_text_map = {}
        for item in translated:
            if isinstance(item, dict) and "seg_id" in item:
                seg_text_map[int(item["seg_id"])] = item.get("translated", "")

        empty_translations = [
            sid for sid in expected_ids
            if not seg_text_map.get(sid, "").strip()
        ]
        if empty_translations:
            errors.append(
                f"Empty translations for seg_ids: {sorted(empty_translations)}"
            )

        is_valid = len(errors) == 0

        if not is_valid:
            logger.warning(
                f"[Validator] Batch validation FAILED with {len(errors)} errors:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )
        else:
            logger.debug(
                f"[Validator] Batch validation passed: "
                f"{len(segments)} segments OK"
            )

        return is_valid, errors

    @staticmethod
    def apply_translations(
        segments: List[PipelineSegment],
        translated: List[dict],
    ) -> List[PipelineSegment]:
        """
        Apply validated translations to segments.
        Timestamps are restored from golden timeline (auto-fix any tampering).

        Args:
            segments: Original PipelineSegments.
            translated: Validated DeepSeek response.

        Returns:
            Segments with translated_text set.
        """
        seg_map = {s.seg_id: s for s in segments}

        for item in translated:
            if not isinstance(item, dict):
                continue

            seg_id = item.get("seg_id")
            if seg_id is None:
                continue

            try:
                seg_id = int(seg_id)
            except (ValueError, TypeError):
                continue

            if seg_id in seg_map:
                text = item.get("translated", "").strip()
                if text:
                    seg_map[seg_id].translated_text = text
                    # Timestamps are NOT updated from DeepSeek response —
                    # golden timeline is immutable

        return segments

    @staticmethod
    def validate_segment_count(
        segments: List[PipelineSegment],
    ) -> Tuple[bool, List[str]]:
        """
        Post-full-translation check: verify all segments have translations.

        Returns:
            (is_valid, errors)
        """
        errors = []
        empty = [
            s.seg_id for s in segments
            if not s.translated_text.strip()
        ]
        if empty:
            errors.append(
                f"{len(empty)} segments have no translation: {sorted(empty)}"
            )

        return len(errors) == 0, errors
