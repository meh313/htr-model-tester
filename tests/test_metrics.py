"""Tests for Unicode-aware CER and WER calculations."""

from htr_tester.metrics import (
    calculate_error_metrics,
    levenshtein_distance,
    normalize_text,
)


def test_levenshtein_distance_counts_substitution_insertion_and_deletion() -> None:
    """The distance implementation should match standard edit distance."""
    assert levenshtein_distance("kitten", "sitting") == 3


def test_nfd_normalization_equates_composed_and_decomposed_accents() -> None:
    """Equivalent Unicode spellings should not produce character errors."""
    composed = "città"
    decomposed = "citta\u0300"
    metrics = calculate_error_metrics(composed, decomposed, normalization="NFD")
    assert metrics.character_errors == 0
    assert metrics.cer == 0


def test_metrics_calculate_character_and_word_errors() -> None:
    """CER and WER should retain their separate denominators."""
    metrics = calculate_error_metrics("uno due", "uno tre", normalization="NFC")
    assert metrics.character_count == 7
    assert metrics.character_errors == 2
    assert metrics.word_count == 2
    assert metrics.word_errors == 1
    assert metrics.wer == 0.5


def test_normalization_can_ignore_case_and_collapse_whitespace() -> None:
    """Optional case folding and whitespace normalization should be stable."""
    assert normalize_text("  Andrea\nGERARDI ", "NFC", False) == "andrea gerardi"
