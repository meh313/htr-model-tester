"""SQLite persistence for local HTR tester runs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .domain import RunRecord


class RunHistoryRepository:
    """Persist every recognition/evaluation attempt in a local SQLite database."""

    def __init__(self, database_path: Path) -> None:
        """Create the database parent directory and initialize its schema."""
        self.database_path = database_path.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def record(
        self,
        *,
        run_type: str,
        status: str,
        input_path: Optional[str] = None,
        dataset_path: Optional[str] = None,
        model_paths: Sequence[str] = (),
        device: Optional[str] = None,
        line_count: Optional[int] = None,
        prediction: Optional[str] = None,
        elapsed_seconds: Optional[float] = None,
        report_path: Optional[str] = None,
        error: Optional[str] = None,
        details: Optional[Mapping[str, Any]] = None,
    ) -> int:
        """Insert one successful or failed run and return its database ID."""
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        details_json = json.dumps(
            dict(details or {}),
            ensure_ascii=False,
            default=str,
        )
        with sqlite3.connect(self.database_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO runs (
                    created_at, run_type, status, input_path, dataset_path,
                    model_paths_json, device, line_count, prediction,
                    elapsed_seconds, report_path, error, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    run_type,
                    status,
                    input_path,
                    dataset_path,
                    json.dumps(list(model_paths), ensure_ascii=False),
                    device,
                    line_count,
                    prediction,
                    elapsed_seconds,
                    report_path,
                    error,
                    details_json,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return the new run ID.")
            return int(cursor.lastrowid)

    def list_runs(self, limit: int = 200) -> tuple[RunRecord, ...]:
        """Return the newest persisted runs first."""
        bounded_limit = max(1, min(limit, 10_000))
        with sqlite3.connect(self.database_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?",
                (bounded_limit,),
            ).fetchall()
        return tuple(self._row_to_record(row) for row in rows)

    def get_run(self, run_id: int) -> Optional[RunRecord]:
        """Return one run by ID, or ``None`` when it does not exist."""
        with sqlite3.connect(self.database_path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        return None if row is None else self._row_to_record(row)

    def update_input_path(self, run_id: int, input_path: str) -> None:
        """Relink one run to an archived local source image."""
        with sqlite3.connect(self.database_path) as connection:
            cursor = connection.execute(
                "UPDATE runs SET input_path = ? WHERE id = ?",
                (input_path, run_id),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Run {run_id} was not found.")

    def _initialize_schema(self) -> None:
        """Create the append-only run table and its timestamp index."""
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    run_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    input_path TEXT,
                    dataset_path TEXT,
                    model_paths_json TEXT NOT NULL,
                    device TEXT,
                    line_count INTEGER,
                    prediction TEXT,
                    elapsed_seconds REAL,
                    report_path TEXT,
                    error TEXT,
                    details_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_created_at "
                "ON runs (created_at DESC)"
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> RunRecord:
        """Decode one SQLite row into the typed domain record."""
        return RunRecord(
            id=int(row["id"]),
            created_at=str(row["created_at"]),
            run_type=str(row["run_type"]),
            status=str(row["status"]),
            input_path=row["input_path"],
            dataset_path=row["dataset_path"],
            model_paths=tuple(json.loads(row["model_paths_json"])),
            device=row["device"],
            line_count=(
                None
                if row["line_count"] is None
                else int(row["line_count"])
            ),
            prediction=row["prediction"],
            elapsed_seconds=(
                None
                if row["elapsed_seconds"] is None
                else float(row["elapsed_seconds"])
            ),
            report_path=row["report_path"],
            error=row["error"],
            details=dict(json.loads(row["details_json"])),
        )
