"""Regression tests for UI input normalization helpers."""

from pathlib import Path

import pytest

from htr_tester.ui import _optional_model_path, _selected_model


def test_optional_model_path_accepts_missing_or_blank_values() -> None:
    """Empty Gradio textbox values must not be treated as filesystem paths."""
    assert _optional_model_path(None) is None
    assert _optional_model_path("") is None
    assert _optional_model_path("   ") is None


def test_selected_model_accepts_missing_custom_path(tmp_path: Path) -> None:
    """A missing custom path must fall back to the discovered model selection."""
    model_path = tmp_path / "checkpoint.mlmodel"
    model_path.touch()

    assert _selected_model(str(model_path), None) == model_path.resolve()


def test_optional_model_path_validates_suffix(tmp_path: Path) -> None:
    """A supplied custom path must still be validated as a Kraken model."""
    invalid_path = tmp_path / "checkpoint.txt"
    invalid_path.touch()

    with pytest.raises(ValueError, match=r"Expected a \.mlmodel file"):
        _optional_model_path(str(invalid_path))
