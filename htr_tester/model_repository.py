"""Filesystem repository for Kraken recognition models."""

from __future__ import annotations

from pathlib import Path

from .domain import ModelInfo


class FilesystemModelRepository:
    """Discover `.mlmodel` files below a configured root directory."""

    def __init__(self, root: Path) -> None:
        """Initialize the repository with an absolute search root."""
        self._root = root.expanduser().resolve()

    @property
    def root(self) -> Path:
        """Return the model search root."""
        return self._root

    def list_models(self) -> tuple[ModelInfo, ...]:
        """Return models ordered by most recently modified first."""
        if not self._root.is_dir():
            return ()
        models: list[ModelInfo] = []
        for path in self._root.rglob("*.mlmodel"):
            if not path.is_file():
                continue
            stat = path.stat()
            try:
                relative = path.relative_to(self._root)
            except ValueError:
                relative = path
            models.append(
                ModelInfo(
                    path=path.resolve(),
                    label=str(relative),
                    size_bytes=stat.st_size,
                    modified_timestamp=stat.st_mtime,
                )
            )
        return tuple(
            sorted(
                models,
                key=lambda model: (model.modified_timestamp, model.label),
                reverse=True,
            )
        )

