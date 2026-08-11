"""Application service for PAGE XML transcription generation and verification."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from PIL import Image

from .ground_truth_repository import GroundTruthRepository
from .pagexml_domain import (
    LineReview,
    PageGenerationResult,
    PageVerificationResult,
    PageXmlLine,
    PageXmlPage,
    PageXmlProject,
    PageXmlRegion,
)

ProgressCallback = Callable[[int, int, str], None]


class TranscriptionGateway(Protocol):
    """Boundary required from a vision transcription provider."""

    def transcribe(
        self,
        *,
        line_image: Image.Image,
        region_image: Image.Image,
        provider: str,
        model: str,
        base_url: str,
        api_key: str,
        existing_text: str = "",
        timeout_seconds: float = 240.0,
    ) -> str:
        """Return a transcription suggestion for one exact line crop."""
        ...


class PageCropGateway(Protocol):
    """Boundary required to crop PAGE XML regions and lines."""

    def crop_line(self, page: PageXmlPage, line: PageXmlLine) -> Image.Image:
        """Return one baseline-aware line crop."""
        ...

    def crop_region(
        self,
        page: PageXmlPage,
        region: PageXmlRegion,
    ) -> Image.Image:
        """Return the surrounding region crop used as model context."""
        ...


class PageGroundTruthService:
    """Coordinate resumable AI drafts and explicit operator verification."""

    def __init__(
        self,
        repository: GroundTruthRepository,
        crop_gateway: PageCropGateway,
        transcription_gateway: TranscriptionGateway,
    ) -> None:
        """Store the workflow dependencies."""
        self._repository = repository
        self._crop_gateway = crop_gateway
        self._transcription_gateway = transcription_gateway

    def generate_page_suggestions(
        self,
        project: PageXmlProject,
        page: PageXmlPage,
        *,
        provider: str,
        model: str,
        base_url: str,
        api_key: str,
        skip_existing: bool,
        on_progress: ProgressCallback | None = None,
    ) -> PageGenerationResult:
        """Generate every eligible line sequentially and persist each success."""
        generated = 0
        skipped = 0
        errors: list[str] = []
        total = len(page.lines)
        current = 0
        for region in page.regions:
            region_image: Image.Image | None = None
            for line in region.lines:
                current += 1
                review = self._repository.get_line_review(
                    project.root,
                    page.id,
                    line.id,
                )
                if review.status == "verified" or (
                    skip_existing and bool(review.suggestion.strip())
                ):
                    skipped += 1
                    if on_progress is not None:
                        on_progress(current, total, f"Skipping {line.id}")
                    continue
                if on_progress is not None:
                    on_progress(current, total, f"Transcribing {line.id}")
                try:
                    if region_image is None:
                        region_image = self._crop_gateway.crop_region(page, region)
                    suggestion = self._transcription_gateway.transcribe(
                        line_image=self._crop_gateway.crop_line(page, line),
                        region_image=region_image,
                        provider=provider,
                        model=model,
                        base_url=base_url,
                        api_key=api_key,
                        existing_text=line.transkribus_text,
                    )
                    self._repository.save_line_review(
                        project.root,
                        page.id,
                        line.id,
                        suggestion=suggestion,
                        verified_text=review.verified_text,
                        status="draft",
                    )
                    generated += 1
                except ConnectionError as exc:
                    errors.append(f"{line.id}: {exc}")
                    return PageGenerationResult(
                        total_lines=total,
                        generated_lines=generated,
                        skipped_lines=skipped,
                        failed_lines=len(errors),
                        unprocessed_lines=total - current,
                        errors=tuple(errors),
                    )
                except Exception as exc:  # Continue so one bad crop does not lose the page run.
                    errors.append(f"{line.id}: {exc}")
        return PageGenerationResult(
            total_lines=total,
            generated_lines=generated,
            skipped_lines=skipped,
            failed_lines=len(errors),
            unprocessed_lines=0,
            errors=tuple(errors),
        )

    def save_review(
        self,
        project: PageXmlProject,
        page: PageXmlPage,
        line: PageXmlLine,
        *,
        suggestion: str,
        operator_text: str,
        mark_verified: bool,
    ) -> LineReview:
        """Save one draft, accepting the Gemma text when verification is blank."""
        verified_text = operator_text
        status = "draft"
        if mark_verified:
            verified_text = operator_text if operator_text.strip() else suggestion
            if not verified_text.strip():
                raise ValueError(
                    "Generate a Gemma suggestion or enter a transcription before verification."
                )
            status = "verified"
        self._repository.save_line_review(
            project.root,
            page.id,
            line.id,
            suggestion=suggestion,
            verified_text=verified_text,
            status=status,
        )
        return self._repository.get_line_review(project.root, page.id, line.id)

    def verify_page_suggestions(
        self,
        project: PageXmlProject,
        page: PageXmlPage,
    ) -> PageVerificationResult:
        """Verify all page drafts while preserving already verified text."""
        verified = 0
        skipped = 0
        for line in page.lines:
            review = self._repository.get_line_review(
                project.root,
                page.id,
                line.id,
            )
            if review.status == "verified":
                skipped += 1
                continue
            accepted_text = (
                review.verified_text
                if review.verified_text.strip()
                else review.suggestion
            )
            if not accepted_text.strip():
                skipped += 1
                continue
            self._repository.save_line_review(
                project.root,
                page.id,
                line.id,
                suggestion=review.suggestion,
                verified_text=accepted_text,
                status="verified",
            )
            verified += 1
        return PageVerificationResult(
            verified_lines=verified,
            skipped_lines=skipped,
        )
