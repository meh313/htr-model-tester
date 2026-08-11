"""Archiving and reconstruction services for persisted whole-page runs."""

from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .domain import PageLineResult, PageRecognitionResult, RunRecord


class RunReplayService:
    """Archive page inputs and reconstruct page results without inference."""

    def __init__(self, asset_directory: Path) -> None:
        """Initialize the stable local directory used for page source copies."""
        self.asset_directory = asset_directory.resolve()
        self.asset_directory.mkdir(parents=True, exist_ok=True)

    def archive_page(self, source_path: Path) -> Path:
        """Copy an uploaded page to stable local storage for later replay."""
        source_path = source_path.resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Page image not found: {source_path}")
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", source_path.stem).strip("_")
        if not safe_stem:
            safe_stem = "page"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = source_path.suffix.lower() or ".img"
        destination = self.asset_directory / (
            f"{timestamp}_{uuid4().hex[:10]}_{safe_stem}{suffix}"
        )
        shutil.copy2(source_path, destination)
        return destination

    def reconstruct_page(self, record: RunRecord) -> PageRecognitionResult:
        """Rebuild a page result from one successful whole-page history record."""
        if record.run_type != "whole_page":
            raise ValueError("Only whole-page runs can rebuild detected line crops.")
        if record.status != "success":
            raise ValueError("A failed run has no detected lines to reopen.")
        if not record.input_path:
            raise ValueError("This run does not contain a source page path.")

        image_path = Path(record.input_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(
                "The source page for this run no longer exists at "
                f"{record.input_path}"
            )
        raw_lines = record.details.get("lines")
        if not isinstance(raw_lines, list) or not raw_lines:
            raise ValueError("This run does not contain saved line coordinates.")

        lines: list[PageLineResult] = []
        for position, raw_line in enumerate(raw_lines, start=1):
            if not isinstance(raw_line, dict):
                raise ValueError(f"Invalid line data at position {position}.")
            bbox = self._bbox(raw_line.get("bbox"), position)
            boundary = self._points(raw_line.get("boundary"))
            if not boundary:
                left, top, right, bottom = bbox
                boundary = (
                    (left, top),
                    (right - 1, top),
                    (right - 1, bottom - 1),
                    (left, bottom - 1),
                )
            baseline = self._points(raw_line.get("baseline"))
            confidences = self._confidences(raw_line)
            index = int(raw_line.get("index", position))
            lines.append(
                PageLineResult(
                    index=index,
                    line_id=str(
                        raw_line.get("line_id", f"history-{record.id}-{index}")
                    ),
                    prediction=str(raw_line.get("prediction", "")),
                    character_confidences=confidences,
                    baseline=baseline,
                    boundary=boundary,
                    bbox=bbox,
                )
            )

        model_path = Path(
            record.model_paths[0] if record.model_paths else "unknown.mlmodel"
        )
        return PageRecognitionResult(
            image_path=image_path,
            model_path=model_path,
            lines=tuple(lines),
            segmentation_seconds=float(
                record.details.get("segmentation_seconds", 0.0)
            ),
            recognition_seconds=float(
                record.details.get(
                    "recognition_seconds",
                    record.elapsed_seconds or 0.0,
                )
            ),
        )

    @staticmethod
    def _bbox(value: Any, position: int) -> tuple[int, int, int, int]:
        """Validate one stored four-coordinate crop box."""
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError(f"Line {position} has no valid crop box.")
        bbox = tuple(int(coordinate) for coordinate in value)
        left, top, right, bottom = bbox
        if right <= left or bottom <= top:
            raise ValueError(f"Line {position} has an invalid crop box.")
        return left, top, right, bottom

    @staticmethod
    def _points(value: Any) -> tuple[tuple[int, int], ...]:
        """Decode an optional list of two-coordinate points."""
        if not isinstance(value, (list, tuple)):
            return ()
        points: list[tuple[int, int]] = []
        for point in value:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                return ()
            points.append((int(point[0]), int(point[1])))
        return tuple(points)

    @staticmethod
    def _confidences(raw_line: dict[str, Any]) -> tuple[float, ...]:
        """Decode full confidences or fall back to the stored line mean."""
        raw_confidences = raw_line.get("character_confidences")
        if isinstance(raw_confidences, (list, tuple)):
            return tuple(float(value) for value in raw_confidences)
        mean_confidence = raw_line.get("confidence")
        if isinstance(mean_confidence, (int, float)):
            return (float(mean_confidence),)
        return ()
