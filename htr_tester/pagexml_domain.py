"""Domain objects for PAGE XML ground-truth preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

Point = tuple[int, int]
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class PageXmlLine:
    """One ordered PAGE XML text line and its source geometry."""

    id: str
    order: int
    region_id: str
    boundary: tuple[Point, ...]
    baseline: tuple[Point, ...]
    bbox: Box
    transkribus_text: str


@dataclass(frozen=True)
class PageXmlRegion:
    """One ordered text region, including its suggested death-act group."""

    id: str
    order: int
    is_paragraph: bool
    suggested_act_id: str
    boundary: tuple[Point, ...]
    bbox: Box
    lines: tuple[PageXmlLine, ...]


@dataclass(frozen=True)
class PageXmlPage:
    """One image and its paired Transkribus PAGE XML document."""

    id: str
    image_path: Path
    xml_path: Path
    width: int
    height: int
    regions: tuple[PageXmlRegion, ...]

    @property
    def lines(self) -> tuple[PageXmlLine, ...]:
        """Return every line in region and line reading order."""
        return tuple(line for region in self.regions for line in region.lines)

    def region(self, region_id: str) -> PageXmlRegion:
        """Return a region by ID or raise a clear validation error."""
        for region in self.regions:
            if region.id == region_id:
                return region
        raise ValueError(f"Region {region_id!r} was not found on page {self.id}.")


@dataclass(frozen=True)
class PageXmlProject:
    """A folder containing paired page images and PAGE XML documents."""

    root: Path
    pages: tuple[PageXmlPage, ...]

    @property
    def line_count(self) -> int:
        """Return the total number of parsed text lines."""
        return sum(len(page.lines) for page in self.pages)

    @property
    def region_count(self) -> int:
        """Return the total number of parsed text regions."""
        return sum(len(page.regions) for page in self.pages)

    def page(self, page_id: str) -> PageXmlPage:
        """Return a page by ID or raise a clear validation error."""
        for page in self.pages:
            if page.id == page_id:
                return page
        raise ValueError(f"Page {page_id!r} was not found in {self.root}.")


@dataclass(frozen=True)
class LineReview:
    """Persisted AI suggestion and operator-controlled transcription state."""

    suggestion: str = ""
    verified_text: str = ""
    status: str = "unreviewed"
    updated_at: Optional[str] = None


@dataclass(frozen=True)
class ReviewStats:
    """Aggregate review progress for one PAGE XML project."""

    total_lines: int
    drafted_lines: int
    verified_lines: int


@dataclass(frozen=True)
class PageGenerationResult:
    """Outcome of one sequential page-wide Gemma generation run."""

    total_lines: int
    generated_lines: int
    skipped_lines: int
    failed_lines: int
    unprocessed_lines: int
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class PageVerificationResult:
    """Outcome of accepting every available draft on one page."""

    verified_lines: int
    skipped_lines: int


@dataclass(frozen=True)
class VisionModelOption:
    """One selectable vision-capable transcription model."""

    id: str
    name: str


@dataclass(frozen=True)
class TrainingExport:
    """Paths and counts produced by one verified training-data export."""

    directory: Path
    archive_path: Path
    verified_lines: int
    training_pages: int
    validation_pages: int
    test_pages: int
