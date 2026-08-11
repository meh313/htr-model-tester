"""Parse and render Transkribus PAGE XML projects without changing sources."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Optional

from PIL import Image, ImageDraw, ImageOps

from .pagexml_domain import (
    Box,
    PageXmlLine,
    PageXmlPage,
    PageXmlProject,
    PageXmlRegion,
    Point,
)

_ORDER_PATTERN = re.compile(r"readingOrder\s*\{\s*index:(\d+);\s*\}")
_PARAGRAPH_PATTERN = re.compile(
    r"structure\s*\{\s*type:paragraph;\s*\}", re.IGNORECASE
)
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


class PageXmlService:
    """Load PAGE XML geometry and create reviewer images and crops."""

    def load_project(self, root: Path) -> PageXmlProject:
        """Load all paired PAGE XML documents below a single export folder."""
        root = root.resolve()
        xml_paths = sorted(root.glob("*.xml"))
        if not xml_paths:
            raise ValueError(f"No PAGE XML files were found in {root}.")
        pages = tuple(self._load_page(xml_path) for xml_path in xml_paths)
        return PageXmlProject(root=root, pages=pages)

    def render_page_overlay(
        self,
        page: PageXmlPage,
        act_ids: dict[str, str],
    ) -> Image.Image:
        """Render region polygons, reading order, act IDs, and line baselines."""
        image = self._open_image(page.image_path)
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        drawer = ImageDraw.Draw(layer)
        palette = (
            (14, 165, 233),
            (168, 85, 247),
            (16, 185, 129),
            (249, 115, 22),
            (236, 72, 153),
            (234, 179, 8),
        )
        for region in page.regions:
            act_id = act_ids.get(region.id, region.suggested_act_id)
            color = palette[sum(ord(char) for char in act_id) % len(palette)]
            if len(region.boundary) >= 3:
                drawer.polygon(
                    region.boundary,
                    fill=(*color, 34),
                    outline=(*color, 245),
                    width=5,
                )
            for line in region.lines:
                if len(line.baseline) >= 2:
                    drawer.line(line.baseline, fill=(*color, 210), width=2)
            label = f"R{region.order} · {act_id}"
            if region.is_paragraph:
                label += " · paragraph"
            label_position = (region.bbox[0] + 4, max(0, region.bbox[1] - 22))
            bounds = drawer.textbbox(label_position, label)
            drawer.rectangle(bounds, fill=(15, 23, 42, 225))
            drawer.text(label_position, label, fill=(255, 255, 255, 255))
        return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")

    def crop_region(self, page: PageXmlPage, region: PageXmlRegion) -> Image.Image:
        """Return one padded region crop for contextual transcription."""
        return self._open_image(page.image_path).crop(
            self._padded_box(region.bbox, page.width, page.height, padding=12)
        )

    def crop_line(self, page: PageXmlPage, line: PageXmlLine) -> Image.Image:
        """Return the exact TextLine box without adding crop padding."""
        return self._open_image(page.image_path).crop(line.bbox)

    def _load_page(self, xml_path: Path) -> PageXmlPage:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        page_element = self._first(root.iter(), "Page")
        if page_element is None:
            raise ValueError(f"PAGE XML has no Page element: {xml_path}")
        image_path = self._resolve_image(xml_path, page_element.get("imageFilename"))
        with Image.open(image_path) as source:
            actual_width, actual_height = ImageOps.exif_transpose(source).size
        width = int(page_element.get("imageWidth", actual_width))
        height = int(page_element.get("imageHeight", actual_height))
        if (width, height) != (actual_width, actual_height):
            width, height = actual_width, actual_height

        raw_regions = [
            element
            for element in page_element
            if self._local_name(element.tag) == "TextRegion"
        ]
        ordered_regions = sorted(
            enumerate(raw_regions),
            key=lambda item: self._reading_order(item[1], item[0]),
        )
        act_number = 0
        regions: list[PageXmlRegion] = []
        for fallback_index, region_element in ordered_regions:
            custom = region_element.get("custom", "")
            is_paragraph = bool(_PARAGRAPH_PATTERN.search(custom))
            if not is_paragraph:
                act_number += 1
            suggested_act_id = (
                f"{xml_path.stem}-act-{act_number:02d}"
                if act_number > 0
                else f"{xml_path.stem}-continuation"
            )
            region_boundary = self._element_points(region_element, "Coords")
            region_bbox = self._bbox(region_boundary, width, height)
            raw_lines = [
                element
                for element in region_element
                if self._local_name(element.tag) == "TextLine"
            ]
            ordered_lines = sorted(
                enumerate(raw_lines),
                key=lambda item: self._reading_order(item[1], item[0]),
            )
            region_id = region_element.get("id") or f"region-{fallback_index + 1}"
            lines: list[PageXmlLine] = []
            for line_index, line_element in ordered_lines:
                boundary = self._element_points(line_element, "Coords")
                baseline = self._element_points(line_element, "Baseline")
                geometry = boundary or baseline
                lines.append(
                    PageXmlLine(
                        id=line_element.get("id") or f"{region_id}-line-{line_index + 1}",
                        order=len(lines) + 1,
                        region_id=region_id,
                        boundary=boundary,
                        baseline=baseline,
                        bbox=self._bbox(geometry, width, height),
                        transkribus_text=self._line_text(line_element),
                    )
                )
            regions.append(
                PageXmlRegion(
                    id=region_id,
                    order=len(regions) + 1,
                    is_paragraph=is_paragraph,
                    suggested_act_id=suggested_act_id,
                    boundary=region_boundary,
                    bbox=region_bbox,
                    lines=tuple(lines),
                )
            )
        return PageXmlPage(
            id=xml_path.stem,
            image_path=image_path,
            xml_path=xml_path.resolve(),
            width=width,
            height=height,
            regions=tuple(regions),
        )

    @staticmethod
    def _local_name(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    @classmethod
    def _first(
        cls,
        elements: Iterable[ET.Element],
        local_name: str,
    ) -> Optional[ET.Element]:
        for element in elements:
            if cls._local_name(element.tag) == local_name:
                return element
        return None

    @classmethod
    def _element_points(
        cls,
        parent: ET.Element,
        child_name: str,
    ) -> tuple[Point, ...]:
        child = cls._first(iter(parent), child_name)
        if child is None:
            return ()
        points: list[Point] = []
        for value in child.get("points", "").split():
            coordinates = value.split(",", 1)
            if len(coordinates) != 2:
                continue
            points.append((int(float(coordinates[0])), int(float(coordinates[1]))))
        return tuple(points)

    @classmethod
    def _line_text(cls, line: ET.Element) -> str:
        for element in line.iter():
            if cls._local_name(element.tag) == "Unicode":
                return (element.text or "").strip()
        return ""

    @staticmethod
    def _reading_order(element: ET.Element, fallback: int) -> int:
        match = _ORDER_PATTERN.search(element.get("custom", ""))
        return int(match.group(1)) if match else fallback

    @staticmethod
    def _bbox(points: tuple[Point, ...], width: int, height: int) -> Box:
        if not points:
            raise ValueError("PAGE XML contains an element without usable geometry.")
        left = max(0, min(point[0] for point in points))
        top = max(0, min(point[1] for point in points))
        right = min(width, max(point[0] for point in points) + 1)
        bottom = min(height, max(point[1] for point in points) + 1)
        if right <= left or bottom <= top:
            raise ValueError("PAGE XML contains invalid element geometry.")
        return left, top, right, bottom

    @staticmethod
    def _padded_box(
        box: Box,
        width: int,
        height: int,
        padding: int,
    ) -> Box:
        return (
            max(0, box[0] - padding),
            max(0, box[1] - padding),
            min(width, box[2] + padding),
            min(height, box[3] + padding),
        )

    @staticmethod
    def _open_image(path: Path) -> Image.Image:
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).convert("RGB")

    @staticmethod
    def _resolve_image(xml_path: Path, image_filename: Optional[str]) -> Path:
        if image_filename:
            candidate = xml_path.parent / Path(image_filename).name
            if candidate.is_file():
                return candidate.resolve()
        for suffix in _IMAGE_SUFFIXES:
            candidate = xml_path.with_suffix(suffix)
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"No page image is paired with {xml_path.name}.")
