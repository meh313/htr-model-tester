"""Kraken-backed recognition and batch evaluation service."""

from __future__ import annotations

import csv
import gc
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image, ImageOps
from kraken import blla
from kraken.containers import BBoxLine, Segmentation
from kraken.lib.models import load_any
from kraken.lib.vgsl import TorchVGSLModel
from kraken.rpred import rpred

from .domain import (
    BatchEvaluation,
    ErrorMetrics,
    EvaluationRow,
    PageLineResult,
    PageRecognitionResult,
    RecognitionResult,
)
from .metrics import calculate_error_metrics

IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
)


class RecognitionService:
    """Recognize line crops and evaluate paired datasets with cached models."""

    def __init__(self, results_directory: Path, cache_size: int = 2) -> None:
        """Initialize the service and bounded model cache."""
        self._results_directory = results_directory.resolve()
        self._cache_size = max(1, cache_size)
        self._models: OrderedDict[tuple[Path, str], Any] = OrderedDict()
        self._segmentation_models: dict[Path, Any] = {}
        self._lock = threading.RLock()

    def recognize(
        self,
        image_path: Path,
        model_path: Path,
        device: str,
        base_direction: str = "auto",
    ) -> RecognitionResult:
        """Recognize a full line/field crop using one Kraken model."""
        image_path = image_path.resolve()
        model_path = model_path.resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Model not found: {model_path}")

        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).copy()
        if image.mode not in {"1", "L", "RGB"}:
            image = image.convert("RGB")
        width, height = image.size
        if width < 2 or height < 2:
            raise ValueError("The uploaded crop is too small to recognize.")

        base_dir = None if base_direction == "auto" else base_direction
        text_direction = (
            "horizontal-rl" if base_direction == "R" else "horizontal-lr"
        )
        line = BBoxLine(
            id="line-0",
            bbox=(0, 0, width, height),
            imagename=str(image_path),
            base_dir=base_dir,
            text_direction=text_direction,
        )
        segmentation = Segmentation(
            type="bbox",
            imagename=str(image_path),
            text_direction=text_direction,
            script_detection=False,
            lines=[line],
            regions={},
        )
        bidi_reordering: bool | str = (
            True if base_direction == "auto" else base_direction
        )

        started = time.perf_counter()
        with self._lock:
            model = self._get_model(model_path, device)
            record = next(
                rpred(
                    model,
                    image,
                    segmentation,
                    bidi_reordering=bidi_reordering,
                    no_legacy_polygons=True,
                )
            )
        elapsed = time.perf_counter() - started
        confidences = tuple(float(value) for value in record.confidences)
        return RecognitionResult(
            image_path=image_path,
            model_path=model_path,
            prediction=record.prediction,
            character_confidences=confidences,
            elapsed_seconds=elapsed,
        )

    def recognize_page(
        self,
        image_path: Path,
        model_path: Path,
        device: str,
        base_direction: str = "L",
        segmentation_model_path: Optional[Path] = None,
    ) -> PageRecognitionResult:
        """Segment a complete page with BLLA and recognize its lines."""
        image_path = image_path.resolve()
        model_path = model_path.resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Model not found: {model_path}")

        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).copy()
        if image.mode not in {"1", "L", "RGB"}:
            image = image.convert("RGB")
        width, height = image.size
        if width < 16 or height < 16:
            raise ValueError("The uploaded page is too small to segment.")

        text_direction = (
            "horizontal-rl" if base_direction == "R" else "horizontal-lr"
        )
        bidi_reordering: bool | str = (
            True if base_direction == "auto" else base_direction
        )

        with self._lock:
            segmentation_model = self._get_segmentation_model(
                segmentation_model_path
            )
            segmentation_started = time.perf_counter()
            segmentation = blla.segment(
                image,
                text_direction=text_direction,
                model=segmentation_model,
                device=device,
                raise_on_error=False,
                autocast=device.startswith("cuda"),
            )
            segmentation_seconds = time.perf_counter() - segmentation_started
            if not segmentation.lines:
                raise ValueError(
                    "BLLA did not detect any text lines on this page."
                )

            recognition_model = self._get_model(model_path, device)
            recognition_started = time.perf_counter()
            records = list(
                rpred(
                    recognition_model,
                    image,
                    segmentation,
                    bidi_reordering=bidi_reordering,
                    no_legacy_polygons=True,
                )
            )
            recognition_seconds = time.perf_counter() - recognition_started

        if len(records) != len(segmentation.lines):
            raise RuntimeError(
                "Kraken returned a different number of predictions than "
                "BLLA line regions."
            )

        lines: list[PageLineResult] = []
        for index, (line, record) in enumerate(
            zip(segmentation.lines, records, strict=True),
            start=1,
        ):
            boundary = tuple(
                (int(point[0]), int(point[1])) for point in line.boundary
            )
            baseline = tuple(
                (int(point[0]), int(point[1])) for point in line.baseline
            )
            lines.append(
                PageLineResult(
                    index=index,
                    line_id=line.id,
                    prediction=record.prediction,
                    character_confidences=tuple(
                        float(value) for value in record.confidences
                    ),
                    baseline=baseline,
                    boundary=boundary,
                    bbox=self._line_bbox(boundary, width, height),
                )
            )

        return PageRecognitionResult(
            image_path=image_path,
            model_path=model_path,
            lines=tuple(lines),
            segmentation_seconds=segmentation_seconds,
            recognition_seconds=recognition_seconds,
        )

    def evaluate_folder(
        self,
        dataset_path: Path,
        model_path: Path,
        device: str,
        normalization: str,
        case_sensitive: bool,
        limit: int = 0,
        base_direction: str = "auto",
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> BatchEvaluation:
        """Evaluate all image/`.gt.txt` pairs below a directory."""
        dataset_path = dataset_path.resolve()
        candidates = sorted(
            path
            for path in dataset_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if limit > 0:
            candidates = candidates[:limit]
        if not candidates:
            raise ValueError(f"No supported images found in {dataset_path}")

        paired: list[tuple[Path, Path]] = []
        missing: list[Path] = []
        for image_path in candidates:
            ground_truth_path = image_path.with_suffix(".gt.txt")
            if ground_truth_path.is_file():
                paired.append((image_path, ground_truth_path))
            else:
                missing.append(image_path)
        if not paired:
            raise ValueError(
                "No image has a sibling ground-truth file such as "
                "`sample.jpg` + `sample.gt.txt`."
            )

        rows: list[EvaluationRow] = []
        for index, (image_path, ground_truth_path) in enumerate(paired, start=1):
            if progress_callback:
                progress_callback(index - 1, len(paired))
            ground_truth = ground_truth_path.read_text(
                encoding="utf-8", errors="strict"
            ).strip()
            recognition = self.recognize(
                image_path=image_path,
                model_path=model_path,
                device=device,
                base_direction=base_direction,
            )
            metrics = calculate_error_metrics(
                ground_truth,
                recognition.prediction,
                normalization=normalization,
                case_sensitive=case_sensitive,
            )
            rows.append(
                EvaluationRow(
                    image_path=image_path,
                    ground_truth_path=ground_truth_path,
                    ground_truth=ground_truth,
                    recognition=recognition,
                    metrics=metrics,
                )
            )
        if progress_callback:
            progress_callback(len(paired), len(paired))

        aggregate = ErrorMetrics(
            character_count=sum(row.metrics.character_count for row in rows),
            character_errors=sum(row.metrics.character_errors for row in rows),
            word_count=sum(row.metrics.word_count for row in rows),
            word_errors=sum(row.metrics.word_errors for row in rows),
        )
        report_path = self._write_report(
            model_path=model_path,
            dataset_path=dataset_path,
            rows=rows,
            aggregate=aggregate,
        )
        return BatchEvaluation(
            model_path=model_path,
            dataset_path=dataset_path,
            rows=tuple(rows),
            aggregate_metrics=aggregate,
            missing_ground_truth=tuple(missing),
            report_path=report_path,
        )

    def clear_cache(self) -> None:
        """Unload all cached Kraken models and release available CUDA memory."""
        with self._lock:
            self._models.clear()
            self._segmentation_models.clear()
            gc.collect()
            self._empty_cuda_cache()

    def _get_model(self, model_path: Path, device: str) -> Any:
        """Return a cached model or load it on the requested device."""
        cache_key = (model_path, device)
        if cache_key in self._models:
            self._models.move_to_end(cache_key)
            return self._models[cache_key]
        model = load_any(model_path, device=device)
        self._models[cache_key] = model
        self._models.move_to_end(cache_key)
        while len(self._models) > self._cache_size:
            self._models.popitem(last=False)
            gc.collect()
            self._empty_cuda_cache()
        return model

    def _get_segmentation_model(
        self,
        model_path: Optional[Path],
    ) -> Any:
        """Return the cached default or custom BLLA segmentation model."""
        resolved_path = (
            Path(blla.__file__).resolve().with_name("blla.mlmodel")
            if model_path is None
            else model_path.resolve()
        )
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"BLLA segmentation model not found: {resolved_path}"
            )
        if resolved_path not in self._segmentation_models:
            self._segmentation_models[resolved_path] = (
                TorchVGSLModel.load_model(resolved_path)
            )
        return self._segmentation_models[resolved_path]

    @staticmethod
    def _line_bbox(
        boundary: tuple[tuple[int, int], ...],
        image_width: int,
        image_height: int,
        padding: int = 6,
    ) -> tuple[int, int, int, int]:
        """Return a clipped PIL-style crop box around one line polygon."""
        if not boundary:
            raise ValueError("BLLA returned a line without a boundary polygon.")
        left = max(0, min(point[0] for point in boundary) - padding)
        top = max(0, min(point[1] for point in boundary) - padding)
        right = min(
            image_width,
            max(point[0] for point in boundary) + padding + 1,
        )
        bottom = min(
            image_height,
            max(point[1] for point in boundary) + padding + 1,
        )
        if right <= left or bottom <= top:
            raise ValueError("BLLA returned an invalid line boundary.")
        return left, top, right, bottom

    @staticmethod
    def _empty_cuda_cache() -> None:
        """Release unused CUDA allocations when PyTorch has CUDA enabled."""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            return

    def _write_report(
        self,
        model_path: Path,
        dataset_path: Path,
        rows: list[EvaluationRow],
        aggregate: ErrorMetrics,
    ) -> Path:
        """Persist one UTF-8 CSV report with a timestamped unique name."""
        self._results_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe_model = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in model_path.stem
        )
        report_path = self._results_directory / f"{timestamp}_{safe_model}.csv"
        with report_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "image",
                    "ground_truth_file",
                    "ground_truth",
                    "prediction",
                    "character_count",
                    "character_errors",
                    "cer",
                    "word_count",
                    "word_errors",
                    "wer",
                    "mean_confidence",
                    "elapsed_seconds",
                    "model",
                    "dataset",
                ],
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "image": str(row.image_path),
                        "ground_truth_file": str(row.ground_truth_path),
                        "ground_truth": row.ground_truth,
                        "prediction": row.recognition.prediction,
                        "character_count": row.metrics.character_count,
                        "character_errors": row.metrics.character_errors,
                        "cer": f"{row.metrics.cer:.8f}",
                        "word_count": row.metrics.word_count,
                        "word_errors": row.metrics.word_errors,
                        "wer": f"{row.metrics.wer:.8f}",
                        "mean_confidence": (
                            ""
                            if row.recognition.mean_confidence is None
                            else f"{row.recognition.mean_confidence:.8f}"
                        ),
                        "elapsed_seconds": f"{row.recognition.elapsed_seconds:.6f}",
                        "model": str(model_path),
                        "dataset": str(dataset_path),
                    }
                )
            writer.writerow(
                {
                    "image": "__AGGREGATE__",
                    "character_count": aggregate.character_count,
                    "character_errors": aggregate.character_errors,
                    "cer": f"{aggregate.cer:.8f}",
                    "word_count": aggregate.word_count,
                    "word_errors": aggregate.word_errors,
                    "wer": f"{aggregate.wer:.8f}",
                    "model": str(model_path),
                    "dataset": str(dataset_path),
                }
            )
        return report_path
