"""Tests for durable local run history."""

from pathlib import Path

from htr_tester.run_history import RunHistoryRepository


def test_run_history_persists_success_and_unicode_details(tmp_path: Path) -> None:
    """Run records should survive a new repository instance without data loss."""
    database = tmp_path / "history.db3"
    repository = RunHistoryRepository(database)
    run_id = repository.record(
        run_type="whole_page",
        status="success",
        input_path=r"E:\Italian\pagina.jpg",
        model_paths=[r"E:\Italian\checkpoint_11.mlmodel"],
        device="cuda:0",
        line_count=3,
        prediction="città di Viggiano",
        elapsed_seconds=2.5,
        details={"lines": [{"prediction": "città"}]},
    )

    reopened = RunHistoryRepository(database)
    record = reopened.get_run(run_id)

    assert record is not None
    assert record.status == "success"
    assert record.model_paths == (r"E:\Italian\checkpoint_11.mlmodel",)
    assert record.prediction == "città di Viggiano"
    assert record.details["lines"][0]["prediction"] == "città"


def test_run_history_keeps_failed_attempts(tmp_path: Path) -> None:
    """Failed validation/inference attempts should be visible in history."""
    repository = RunHistoryRepository(tmp_path / "history.db3")
    repository.record(
        run_type="single_crop",
        status="failed",
        error="Upload a crop first.",
    )

    records = repository.list_runs()

    assert len(records) == 1
    assert records[0].status == "failed"
    assert records[0].error == "Upload a crop first."


def test_run_history_can_relink_missing_source_page(tmp_path: Path) -> None:
    """An older run can point to a newly archived replacement source page."""
    repository = RunHistoryRepository(tmp_path / "history.db3")
    run_id = repository.record(
        run_type="whole_page",
        status="success",
        input_path="/tmp/missing-page.jpg",
        details={"lines": [{"bbox": [0, 0, 10, 10]}]},
    )

    repository.update_input_path(run_id, "/stable/run_assets/page.jpg")
    record = repository.get_run(run_id)

    assert record is not None
    assert record.input_path == "/stable/run_assets/page.jpg"
