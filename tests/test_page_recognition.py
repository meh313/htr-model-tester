"""Tests for whole-page recognition result handling."""

from pathlib import Path

from htr_tester.domain import PageLineResult, PageRecognitionResult
from htr_tester.recognition_service import RecognitionService


def test_line_bbox_adds_padding_and_clips_to_page() -> None:
    """BLLA preview crops must remain inside the source image."""
    bbox = RecognitionService._line_bbox(
        boundary=((2, 3), (40, 3), (40, 20), (2, 20)),
        image_width=42,
        image_height=24,
        padding=6,
    )

    assert bbox == (0, 0, 42, 24)


def test_page_result_preserves_reading_order_and_confidence() -> None:
    """Page transcription should follow BLLA's ordered line sequence."""
    first = PageLineResult(
        index=1,
        line_id="first",
        prediction="Prima riga",
        character_confidences=(0.8, 1.0),
        baseline=((1, 8), (20, 8)),
        boundary=((0, 0), (21, 0), (21, 10), (0, 10)),
        bbox=(0, 0, 22, 11),
    )
    second = PageLineResult(
        index=2,
        line_id="second",
        prediction="Seconda riga",
        character_confidences=(0.9,),
        baseline=((1, 20), (20, 20)),
        boundary=((0, 12), (21, 12), (21, 22), (0, 22)),
        bbox=(0, 11, 22, 23),
    )
    result = PageRecognitionResult(
        image_path=Path("page.jpg"),
        model_path=Path("model.mlmodel"),
        lines=(first, second),
        segmentation_seconds=1.25,
        recognition_seconds=0.75,
    )

    assert result.transcription == "Prima riga\nSeconda riga"
    assert result.mean_confidence == 0.9
    assert result.elapsed_seconds == 2.0
