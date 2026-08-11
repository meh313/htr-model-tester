"""Tests for filesystem model discovery."""

from pathlib import Path

from htr_tester.model_repository import FilesystemModelRepository


def test_repository_discovers_nested_mlmodel_files(tmp_path: Path) -> None:
    """Only `.mlmodel` files should be returned from nested folders."""
    old_model = tmp_path / "old.mlmodel"
    nested = tmp_path / "nested"
    nested.mkdir()
    new_model = nested / "new.mlmodel"
    old_model.write_bytes(b"old")
    new_model.write_bytes(b"new")
    (nested / "ignore.txt").write_text("ignore", encoding="utf-8")

    models = FilesystemModelRepository(tmp_path).list_models()

    assert {model.path for model in models} == {
        old_model.resolve(),
        new_model.resolve(),
    }
    assert all(model.label.endswith(".mlmodel") for model in models)

