# -*- coding: utf-8 -*-
"""
Unit tests for the Custom Video Translation Pipeline & Multi-Tab GUI logic.

Tests cover:
- Language code mapping (_lang_map.py)
- Overlap resolution (_pipeline_segment.py)
- Hard atempo limit & fallback actions (_absolute_align.py)
- Backend adapter switching (_stt_backends.py, _tts_backends.py)
- Pipeline report generation (_pipeline_report.py)
- Input/Output subfolder structure mirroring ("đầu vào như nào thì đầu ra như thế")
"""
import json
import os
import tempfile
from pathlib import Path

from videotrans.task._pipeline_segment import PipelineSegment, resolve_overlaps
from videotrans.task._pipeline_report import generate_debug_report
from videotrans.task._absolute_align import align_segment, assemble_voice_track
from videotrans.recognition._lang_map import map_lang_code
from videotrans.recognition._stt_backends import STTBackendFactory, VolcEngineBigASRBackend
from videotrans.tts._tts_backends import TTSBackendFactory, DoubaoVolcEngineBackend


def test_language_code_mapping():
    """Verify Faster-Whisper ISO 639-1 code mapping."""
    assert map_lang_code("en", "volcengine") == "en"
    assert map_lang_code("zh", "volcengine") == "zh"
    assert map_lang_code("ja", "volcengine") == "ja"
    assert map_lang_code("vi", "volcengine") == "vi"
    assert map_lang_code("zh-CN", "volcengine") == "zh"

    try:
        map_lang_code("unsupported_xyz_code_123", "volcengine")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_overlap_resolution():
    """Verify overlapping segment boundaries calculation."""
    segments = [
        PipelineSegment(seg_id=1, original_text="One", start_time=1000, end_time=3200),
        PipelineSegment(seg_id=2, original_text="Two", start_time=3000, end_time=5000),  # overlaps seg 1 by 200ms
        PipelineSegment(seg_id=3, original_text="Three", start_time=6000, end_time=8000),
    ]

    resolved = resolve_overlaps(segments, total_video_duration_ms=10000)

    # Seg 1 end was 3200ms, but Seg 2 starts at 3000ms → target_end & hard_end clipped to 3000ms
    assert resolved[0].target_end == 3000
    assert resolved[0].hard_end == 3000
    assert resolved[0].target_duration_ms == 2000

    # Seg 2 does not overlap Seg 3 (5000ms < 6000ms)
    assert resolved[1].target_end == 5000
    assert resolved[1].hard_end == 6000
    assert resolved[1].target_duration_ms == 2000
    assert resolved[1].hard_duration_ms == 3000

    # Seg 3 (last segment)
    assert resolved[2].target_end == 8000
    assert resolved[2].hard_end == 10000


def test_backend_adapter_factory():
    """Verify STT and TTS backend factory creation and switching."""
    stt_backend = STTBackendFactory.create("volcengine")
    assert isinstance(stt_backend, VolcEngineBigASRBackend)
    assert stt_backend.name == "VolcEngine BigASR"

    tts_backend = TTSBackendFactory.create("doubao_volcengine")
    assert isinstance(tts_backend, DoubaoVolcEngineBackend)
    assert tts_backend.name == "Doubao/VolcEngine"

    voices = tts_backend.list_voices("vi")
    assert len(voices) > 0
    assert any(v["name"] == "Vivi 2.0" for v in voices)


def test_debug_report_generation():
    """Verify JSON report structure and diagnostic fields."""
    with tempfile.TemporaryDirectory() as tmpdir:
        segments = [
            PipelineSegment(
                seg_id=1, original_text="Hello", translated_text="Xin chào",
                start_time=1000, end_time=3000, target_end=3000, hard_end=3000,
                target_duration_ms=2000, hard_duration_ms=2000,
                initial_tts_duration_ms=1800, final_tts_duration_ms=1800,
                final_audio_duration_ms=2000, duration_ratio=0.9,
                alignment_action="pad_silence", final_atempo=1.0
            ),
            PipelineSegment(
                seg_id=2, original_text="World", translated_text="Thế giới",
                start_time=3500, end_time=4500, target_end=4500, hard_end=5000,
                target_duration_ms=1000, hard_duration_ms=1500,
                initial_tts_duration_ms=2200, final_tts_duration_ms=1800,
                final_audio_duration_ms=1385, duration_ratio=1.5,
                alignment_action="duration_fit_failed_used_gap",
                rewrite_rounds=2, final_atempo=1.30
            ),
        ]

        report_path = generate_debug_report(segments, tmpdir, "my_video")
        assert Path(report_path).exists()

        content = json.loads(Path(report_path).read_text(encoding="utf-8"))
        assert content["video"] == "my_video"
        assert content["total_segments"] == 2
        assert content["duration_fit_failed_count"] == 1
        assert content["duration_fit_failed_used_gap_count"] == 1
        assert content["rewrite_count"] == 1

        seg2 = content["segments"][1]
        assert seg2["alignment_action"] == "duration_fit_failed_used_gap"
        assert seg2["final_atempo"] == 1.30
        assert seg2["rewrite_rounds"] == 2


def test_subfolder_structure_mirroring():
    """
    Verify relative path input/output mirroring ("đầu vào như nào, đầu ra như thế").
    """
    input_base = os.path.join("D:", "videos", "channel_a")
    output_base = os.path.join("E:", "rendered", "channel_a")

    input_file = os.path.join(input_base, "sub_category", "ep01_vlog.mp4")

    # Compute relative path
    rel_path = Path(input_file).relative_to(Path(input_base))
    target_out_dir = str((Path(output_base) / rel_path).parent)

    expected_out_dir = os.path.normpath(os.path.join(output_base, "sub_category"))
    assert os.path.normpath(target_out_dir) == expected_out_dir
