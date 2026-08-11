"""Tests for reopening saved whole-page runs without inference."""

from pathlib import Path

import pytest
from PIL import Image

from htr_tester.domain import RunRecord
from htr_tester.run_replay_service import RunReplayService


def _whole_page_record(image_path: Path) -> RunRecord:
    """Create one representative persisted whole-page record."""
    return RunRecord(
        id=7,
        created_at="2026-07-28T10:00:00+00:00",
        run_type="whole_page",
        status="success",
        input_path=str(image_path),
        dataset_path=None,
        model_paths=("/models/checkpoint_11.mlmodel",),
        device="cuda:0",
        line_count=1,
        prediction="Viggiano",
        elapsed_seconds=2.0,
        report_path=None,
        error=None,
        details={
            "segmentation_seconds": 1.5,
            "recognition_seconds": 0.5,
            "lines": [
                {
                    "index": 1,
                    "line_id": "line-one",
                    "prediction": "Viggiano",
                    "character_confidences": [0.9, 0.8],
                    "baseline": [[4, 16], [28, 16]],
                    "boundary": [[2, 4], [30, 4], [30, 20], [2, 20]],
                    "bbox": [0, 2, 32, 22],
                }
            ],
        },
    )


def test_archive_and_reconstruct_page(tmp_path: Path) -> None:
    """A stable page copy and exact saved geometry should reconstruct a run."""
    source = tmp_path / "uploaded page.png"
    Image.new("RGB", (40, 30), "white").save(source)
    service = RunReplayService(tmp_path / "run_assets")

    archived = service.archive_page(source)
    result = service.reconstruct_page(_whole_page_record(archived))

    assert archived.is_file()
    assert archived.parent == (tmp_path / "run_assets").resolve()
    assert result.image_path == archived
    assert result.transcription == "Viggiano"
    assert result.lines[0].boundary == (
        (2, 4),
        (30, 4),
        (30, 20),
        (2, 20),
    )
    assert result.lines[0].mean_confidence == pytest.approx(0.85)


def test_old_bbox_only_record_can_rebuild_rectangular_overlay(
    tmp_path: Path,
) -> None:
    """Older runs without polygons should fall back to their saved crop box."""
    source = tmp_path / "old-page.jpg"
    Image.new("RGB", (40, 30), "white").save(source)
    record = _whole_page_record(source)
    record.details["lines"][0].pop("boundary")
    record.details["lines"][0].pop("baseline")
    service = RunReplayService(tmp_path / "run_assets")

    result = service.reconstruct_page(record)

    assert result.lines[0].boundary == (
        (0, 2),
        (31, 2),
        (31, 21),
        (0, 21),
    )
    assert result.lines[0].baseline == ()
