"""SQLite repository for resumable PAGE XML transcription review."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .pagexml_domain import LineReview, PageXmlProject, ReviewStats

_VALID_STATUSES = frozenset({"unreviewed", "draft", "verified"})


class GroundTruthRepository:
    """Persist suggestions, verified text, and explicit region-to-act grouping."""

    def __init__(self, database_path: Path) -> None:
        """Initialize review tables beside the existing tester run history."""
        self.database_path = database_path.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def get_line_review(
        self,
        dataset_path: Path,
        page_id: str,
        line_id: str,
    ) -> LineReview:
        """Return the persisted review state or an unreviewed default."""
        with sqlite3.connect(self.database_path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                """
                SELECT suggestion, verified_text, status, updated_at
                FROM pagexml_line_reviews
                WHERE dataset_path = ? AND page_id = ? AND line_id = ?
                """,
                (self._dataset_key(dataset_path), page_id, line_id),
            ).fetchone()
        if row is None:
            return LineReview()
        return LineReview(
            suggestion=str(row["suggestion"]),
            verified_text=str(row["verified_text"]),
            status=str(row["status"]),
            updated_at=str(row["updated_at"]),
        )

    def save_line_review(
        self,
        dataset_path: Path,
        page_id: str,
        line_id: str,
        *,
        suggestion: str,
        verified_text: str,
        status: str,
    ) -> None:
        """Upsert one operator review without changing source PAGE XML."""
        if status not in _VALID_STATUSES:
            raise ValueError(f"Unsupported review status: {status}")
        if status == "verified" and not verified_text.strip():
            raise ValueError("Verified transcription cannot be empty.")
        updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO pagexml_line_reviews (
                    dataset_path, page_id, line_id, suggestion,
                    verified_text, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_path, page_id, line_id) DO UPDATE SET
                    suggestion = excluded.suggestion,
                    verified_text = excluded.verified_text,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    self._dataset_key(dataset_path),
                    page_id,
                    line_id,
                    suggestion,
                    verified_text,
                    status,
                    updated_at,
                ),
            )

    def get_region_act(
        self,
        dataset_path: Path,
        page_id: str,
        region_id: str,
        suggested_act_id: str,
    ) -> str:
        """Return an operator override or the parser's suggested act ID."""
        with sqlite3.connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT act_id FROM pagexml_region_acts
                WHERE dataset_path = ? AND page_id = ? AND region_id = ?
                """,
                (self._dataset_key(dataset_path), page_id, region_id),
            ).fetchone()
        return suggested_act_id if row is None else str(row[0])

    def get_page_act_ids(
        self,
        project: PageXmlProject,
        page_id: str,
    ) -> dict[str, str]:
        """Resolve all region act IDs for one page."""
        page = project.page(page_id)
        return {
            region.id: self.get_region_act(
                project.root,
                page.id,
                region.id,
                region.suggested_act_id,
            )
            for region in page.regions
        }

    def save_region_act(
        self,
        dataset_path: Path,
        page_id: str,
        region_id: str,
        act_id: str,
    ) -> None:
        """Persist an explicit death-act assignment for a region."""
        normalized = act_id.strip()
        if not normalized:
            raise ValueError("Act ID cannot be empty.")
        updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO pagexml_region_acts (
                    dataset_path, page_id, region_id, act_id, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(dataset_path, page_id, region_id) DO UPDATE SET
                    act_id = excluded.act_id,
                    updated_at = excluded.updated_at
                """,
                (
                    self._dataset_key(dataset_path),
                    page_id,
                    region_id,
                    normalized,
                    updated_at,
                ),
            )

    def stats(self, project: PageXmlProject) -> ReviewStats:
        """Return review progress bounded to lines still present in the project."""
        line_keys = {(page.id, line.id) for page in project.pages for line in page.lines}
        drafted = 0
        verified = 0
        with sqlite3.connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT page_id, line_id, suggestion, verified_text, status
                FROM pagexml_line_reviews WHERE dataset_path = ?
                """,
                (self._dataset_key(project.root),),
            ).fetchall()
        for page_id, line_id, suggestion, verified_text, status in rows:
            if (str(page_id), str(line_id)) not in line_keys:
                continue
            if str(status) == "verified" and str(verified_text).strip():
                verified += 1
            elif str(suggestion).strip() or str(verified_text).strip():
                drafted += 1
        return ReviewStats(
            total_lines=project.line_count,
            drafted_lines=drafted,
            verified_lines=verified,
        )

    def _initialize_schema(self) -> None:
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pagexml_line_reviews (
                    dataset_path TEXT NOT NULL,
                    page_id TEXT NOT NULL,
                    line_id TEXT NOT NULL,
                    suggestion TEXT NOT NULL DEFAULT '',
                    verified_text TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'unreviewed',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (dataset_path, page_id, line_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pagexml_region_acts (
                    dataset_path TEXT NOT NULL,
                    page_id TEXT NOT NULL,
                    region_id TEXT NOT NULL,
                    act_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (dataset_path, page_id, region_id)
                )
                """
            )

    @staticmethod
    def _dataset_key(dataset_path: Path) -> str:
        return str(dataset_path.resolve())
