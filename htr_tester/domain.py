"""Domain objects used by recognition and evaluation workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class ModelInfo:
    """A discoverable Kraken recognition model."""

    path: Path
    label: str
    size_bytes: int
    modified_timestamp: float


@dataclass(frozen=True)
class ErrorMetrics:
    """Character- and word-level edit-distance metrics."""

    character_count: int
    character_errors: int
    word_count: int
    word_errors: int

    @property
    def cer(self) -> float:
        """Return character error rate, or zero for two empty strings."""
        if self.character_count == 0:
            return 0.0 if self.character_errors == 0 else 1.0
        return self.character_errors / self.character_count

    @property
    def wer(self) -> float:
        """Return word error rate, or zero for two empty strings."""
        if self.word_count == 0:
            return 0.0 if self.word_errors == 0 else 1.0
        return self.word_errors / self.word_count


@dataclass(frozen=True)
class RecognitionResult:
    """Prediction and timing information for one line image."""

    image_path: Path
    model_path: Path
    prediction: str
    character_confidences: tuple[float, ...]
    elapsed_seconds: float

    @property
    def mean_confidence(self) -> Optional[float]:
        """Return the mean character confidence when characters were emitted."""
        if not self.character_confidences:
            return None
        return sum(self.character_confidences) / len(self.character_confidences)


@dataclass(frozen=True)
class PageLineResult:
    """Recognition result and geometry for one segmented page line."""

    index: int
    line_id: str
    prediction: str
    character_confidences: tuple[float, ...]
    baseline: tuple[tuple[int, int], ...]
    boundary: tuple[tuple[int, int], ...]
    bbox: tuple[int, int, int, int]

    @property
    def mean_confidence(self) -> Optional[float]:
        """Return the mean confidence for the recognized line."""
        if not self.character_confidences:
            return None
        return sum(self.character_confidences) / len(self.character_confidences)


@dataclass(frozen=True)
class PageRecognitionResult:
    """BLLA segmentation and recognition output for one complete page."""

    image_path: Path
    model_path: Path
    lines: tuple[PageLineResult, ...]
    segmentation_seconds: float
    recognition_seconds: float

    @property
    def transcription(self) -> str:
        """Return recognized lines joined in BLLA reading order."""
        return "\n".join(line.prediction for line in self.lines)

    @property
    def mean_confidence(self) -> Optional[float]:
        """Return confidence averaged over every emitted character."""
        confidences = [
            confidence
            for line in self.lines
            for confidence in line.character_confidences
        ]
        if not confidences:
            return None
        return sum(confidences) / len(confidences)

    @property
    def elapsed_seconds(self) -> float:
        """Return combined segmentation and recognition time."""
        return self.segmentation_seconds + self.recognition_seconds


@dataclass(frozen=True)
class RunRecord:
    """One persisted tester execution and its JSON-serializable details."""

    id: int
    created_at: str
    run_type: str
    status: str
    input_path: Optional[str]
    dataset_path: Optional[str]
    model_paths: tuple[str, ...]
    device: Optional[str]
    line_count: Optional[int]
    prediction: Optional[str]
    elapsed_seconds: Optional[float]
    report_path: Optional[str]
    error: Optional[str]
    details: dict[str, Any]


@dataclass(frozen=True)
class EvaluationRow:
    """One ground-truth comparison in a batch evaluation."""

    image_path: Path
    ground_truth_path: Path
    ground_truth: str
    recognition: RecognitionResult
    metrics: ErrorMetrics


@dataclass(frozen=True)
class BatchEvaluation:
    """Aggregate result of evaluating a folder of paired line images."""

    model_path: Path
    dataset_path: Path
    rows: tuple[EvaluationRow, ...]
    aggregate_metrics: ErrorMetrics
    missing_ground_truth: tuple[Path, ...] = field(default_factory=tuple)
    report_path: Optional[Path] = None
