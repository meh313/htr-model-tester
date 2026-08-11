"""Unicode-aware edit-distance metrics for HTR predictions."""

from __future__ import annotations

import unicodedata
from typing import Literal, Sequence, TypeVar, cast

from .domain import ErrorMetrics

T = TypeVar("T")
NORMALIZATION_FORMS = ("NFD", "NFC", "NFKD", "NFKC")


def normalize_text(
    text: str,
    normalization: str = "NFD",
    case_sensitive: bool = True,
) -> str:
    """Normalize Unicode and whitespace for reproducible comparisons."""
    if normalization not in NORMALIZATION_FORMS:
        raise ValueError(f"Unsupported Unicode normalization: {normalization}")
    normalization_form = cast(
        Literal["NFD", "NFC", "NFKD", "NFKC"],
        normalization,
    )
    normalized = unicodedata.normalize(normalization_form, text)
    normalized = " ".join(normalized.split())
    return normalized if case_sensitive else normalized.casefold()


def levenshtein_distance(reference: Sequence[T], hypothesis: Sequence[T]) -> int:
    """Calculate Levenshtein edit distance using two memory-efficient rows."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for reference_index, reference_item in enumerate(reference, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_item in enumerate(hypothesis, start=1):
            substitution_cost = 0 if reference_item == hypothesis_item else 1
            current.append(
                min(
                    current[hypothesis_index - 1] + 1,
                    previous[hypothesis_index] + 1,
                    previous[hypothesis_index - 1] + substitution_cost,
                )
            )
        previous = current
    return previous[-1]


def calculate_error_metrics(
    ground_truth: str,
    prediction: str,
    normalization: str = "NFD",
    case_sensitive: bool = True,
) -> ErrorMetrics:
    """Calculate CER and WER counts after consistent text normalization."""
    reference = normalize_text(ground_truth, normalization, case_sensitive)
    hypothesis = normalize_text(prediction, normalization, case_sensitive)
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    return ErrorMetrics(
        character_count=len(reference),
        character_errors=levenshtein_distance(reference, hypothesis),
        word_count=len(reference_words),
        word_errors=levenshtein_distance(reference_words, hypothesis_words),
    )
