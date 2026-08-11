"""Export operator-verified PAGE XML lines as reproducible Kraken datasets."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import unicodedata
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

from .ground_truth_repository import GroundTruthRepository
from .pagexml_domain import PageXmlPage, PageXmlProject, TrainingExport
from .pagexml_service import PageXmlService


class TrainingExportService:
    """Create immutable line pairs, corrected XML copies, and page-safe splits."""

    def __init__(
        self,
        results_directory: Path,
        pagexml_service: PageXmlService,
        repository: GroundTruthRepository,
    ) -> None:
        """Store exports under the tester's already-allowed results folder."""
        self._results_directory = results_directory.resolve()
        self._pagexml_service = pagexml_service
        self._repository = repository

    def export(
        self,
        project: PageXmlProject,
        *,
        exclude_first_page: bool = True,
    ) -> TrainingExport:
        """Export only explicitly verified non-empty lines without source mutation."""
        eligible_pages: list[PageXmlPage] = []
        page_reviews: dict[str, dict[str, str]] = {}
        for page_index, page in enumerate(project.pages):
            if exclude_first_page and page_index == 0:
                continue
            verified: dict[str, str] = {}
            for line in page.lines:
                review = self._repository.get_line_review(
                    project.root, page.id, line.id
                )
                if review.status == "verified" and review.verified_text.strip():
                    verified[line.id] = review.verified_text.strip()
            if verified:
                eligible_pages.append(page)
                page_reviews[page.id] = verified
        if not eligible_pages:
            raise ValueError(
                "No verified lines are available for export. Mark reviewed lines "
                "as Verified first."
            )

        assignments = self._split_pages(eligible_pages)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        export_root = (
            self._results_directory / "page_ground_truth_exports" / timestamp
        )
        corrected_xml = export_root / "corrected_pagexml"
        corrected_xml.mkdir(parents=True, exist_ok=False)
        for split in ("train", "validation", "test"):
            (export_root / "crops" / split).mkdir(parents=True)

        metadata_rows: list[dict[str, object]] = []
        manifests: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
        verified_count = 0
        for page in eligible_pages:
            split = assignments[page.id]
            act_ids = self._repository.get_page_act_ids(project, page.id)
            verified = page_reviews[page.id]
            self._write_corrected_xml(
                page,
                verified,
                corrected_xml / page.xml_path.name,
            )
            for region in page.regions:
                for line in region.lines:
                    if line.id not in verified:
                        continue
                    safe_line_id = self._safe_name(line.id)
                    image_name = f"{self._safe_name(page.id)}__{safe_line_id}.png"
                    relative_image = Path("crops") / split / image_name
                    image_path = export_root / relative_image
                    ground_truth_path = image_path.with_suffix(".gt.txt")
                    self._pagexml_service.crop_line(page, line).save(
                        image_path, format="PNG", optimize=True
                    )
                    normalized_text = unicodedata.normalize("NFD", verified[line.id])
                    ground_truth_path.write_text(normalized_text, encoding="utf-8")
                    manifests[split].append(relative_image.as_posix())
                    verified_count += 1
                    metadata_rows.append(
                        {
                            "split": split,
                            "page_id": page.id,
                            "source_image": str(page.image_path),
                            "source_xml": str(page.xml_path),
                            "region_order": region.order,
                            "region_id": region.id,
                            "act_id": act_ids[region.id],
                            "is_paragraph": region.is_paragraph,
                            "line_order": line.order,
                            "line_id": line.id,
                            "crop": relative_image.as_posix(),
                            "ground_truth": normalized_text,
                        }
                    )

        for split, paths in manifests.items():
            (export_root / f"{split}_manifest.txt").write_text(
                "\n".join(paths) + ("\n" if paths else ""),
                encoding="utf-8",
            )
        self._write_metadata(export_root / "metadata.csv", metadata_rows)
        (export_root / "act_structure.json").write_text(
            json.dumps(
                {
                    page.id: self._repository.get_page_act_ids(project, page.id)
                    for page in eligible_pages
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (export_root / "README_TRAINING.txt").write_text(
            "Only operator-verified lines are included. Text is UTF-8 NFD.\n"
            "Splits are assigned by complete page; no page crosses splits.\n"
            "Run Kraken from this directory so relative manifest paths resolve.\n"
            "The original JPG and PAGE XML sources were not modified.\n",
            encoding="utf-8",
        )
        archive_path = Path(
            shutil.make_archive(str(export_root), "zip", root_dir=export_root)
        )
        split_pages = {
            split: sum(1 for value in assignments.values() if value == split)
            for split in ("train", "validation", "test")
        }
        return TrainingExport(
            directory=export_root,
            archive_path=archive_path,
            verified_lines=verified_count,
            training_pages=split_pages["train"],
            validation_pages=split_pages["validation"],
            test_pages=split_pages["test"],
        )

    @staticmethod
    def _split_pages(pages: list[PageXmlPage]) -> dict[str, str]:
        ordered = sorted(
            pages,
            key=lambda page: hashlib.sha256(
                f"datafix-italian-htr-v1:{page.id}".encode("utf-8")
            ).hexdigest(),
        )
        count = len(ordered)
        if count < 3:
            return {page.id: "train" for page in ordered}
        validation_count = max(1, round(count * 0.1))
        test_count = max(1, round(count * 0.1))
        if validation_count + test_count >= count:
            validation_count = 1
            test_count = 1
        assignments: dict[str, str] = {}
        for index, page in enumerate(ordered):
            if index < test_count:
                assignments[page.id] = "test"
            elif index < test_count + validation_count:
                assignments[page.id] = "validation"
            else:
                assignments[page.id] = "train"
        return assignments

    @staticmethod
    def _write_corrected_xml(
        page: PageXmlPage,
        verified: dict[str, str],
        destination: Path,
    ) -> None:
        tree = ET.parse(page.xml_path)
        root = tree.getroot()
        namespace = root.tag[1:].split("}", 1)[0] if root.tag.startswith("{") else ""
        if namespace:
            ET.register_namespace("", namespace)
        for element in root.iter():
            if element.tag.rsplit("}", 1)[-1] != "TextLine":
                continue
            line_id = element.get("id", "")
            if line_id not in verified:
                continue
            text_equiv = next(
                (
                    child
                    for child in element
                    if child.tag.rsplit("}", 1)[-1] == "TextEquiv"
                ),
                None,
            )
            if text_equiv is None:
                text_equiv = ET.SubElement(
                    element,
                    f"{{{namespace}}}TextEquiv" if namespace else "TextEquiv",
                )
            text_equiv.attrib.pop("conf", None)
            unicode_element = next(
                (
                    child
                    for child in text_equiv
                    if child.tag.rsplit("}", 1)[-1] == "Unicode"
                ),
                None,
            )
            if unicode_element is None:
                unicode_element = ET.SubElement(
                    text_equiv,
                    f"{{{namespace}}}Unicode" if namespace else "Unicode",
                )
            unicode_element.text = verified[line_id]
        tree.write(destination, encoding="utf-8", xml_declaration=True)

    @staticmethod
    def _write_metadata(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _safe_name(value: str) -> str:
        safe = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in value
        )
        return safe or "line"
