"""Tests for PAGE XML parsing, review persistence, and safe Kraken export."""

from pathlib import Path

import pytest
from PIL import Image

from htr_tester.ground_truth_repository import GroundTruthRepository
from htr_tester.page_ground_truth_service import PageGroundTruthService
from htr_tester.pagexml_service import PageXmlService
from htr_tester.training_export_service import TrainingExportService

PAGE_NAMESPACE = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"


class _FakeTranscriptionGateway:
    """Deterministic vision gateway used by page workflow tests."""

    def __init__(self) -> None:
        """Start with no transcription calls."""
        self.calls = 0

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
        """Return a unique suggestion for every sequential request."""
        del (
            line_image,
            region_image,
            provider,
            model,
            base_url,
            api_key,
            existing_text,
            timeout_seconds,
        )
        self.calls += 1
        return f"Gemma line {self.calls}"


def _write_page(
    root: Path,
    stem: str,
    regions: list[tuple[str, bool, str]],
) -> None:
    """Write one small PAGE XML/image fixture with ordered regions and lines."""
    Image.new("RGB", (160, 160), "white").save(root / f"{stem}.jpg")
    region_xml: list[str] = []
    for index, (region_id, is_paragraph, text) in enumerate(regions):
        custom = f"readingOrder {{index:{index};}}"
        if is_paragraph:
            custom += " structure {type:paragraph;}"
        top = 5 + index * 25
        bottom = top + 20
        region_xml.append(
            f"""
            <TextRegion id="{region_id}" custom="{custom}">
              <Coords points="5,{top} 150,{top} 150,{bottom} 5,{bottom}"/>
              <TextLine id="{region_id}-line" custom="readingOrder {{index:0;}}">
                <Coords points="8,{top + 2} 145,{top + 2} 145,{bottom - 2} 8,{bottom - 2}"/>
                <Baseline points="10,{bottom - 5} 140,{bottom - 5}"/>
                <TextEquiv><Unicode>{text}</Unicode></TextEquiv>
              </TextLine>
            </TextRegion>
            """
        )
    (root / f"{stem}.xml").write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
        <PcGts xmlns="{PAGE_NAMESPACE}">
          <Page imageFilename="{stem}.jpg" imageWidth="160" imageHeight="160">
            {''.join(region_xml)}
          </Page>
        </PcGts>
        """,
        encoding="utf-8",
    )


def _write_overlapping_multiline_page(root: Path) -> None:
    """Write three lines whose PAGE polygons overlap despite separate baselines."""
    Image.new("RGB", (160, 200), "white").save(root / "overlap.jpg")
    (root / "overlap.xml").write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
        <PcGts xmlns="{PAGE_NAMESPACE}">
          <Page imageFilename="overlap.jpg" imageWidth="160" imageHeight="200">
            <TextRegion id="r1" custom="readingOrder {{index:0;}}">
              <Coords points="0,0 159,0 159,199 0,199"/>
              <TextLine id="line-1" custom="readingOrder {{index:0;}}">
                <Coords points="8,20 152,20 152,90 8,90"/>
                <Baseline points="10,50 150,50"/>
                <TextEquiv><Unicode>prima</Unicode></TextEquiv>
              </TextLine>
              <TextLine id="line-2" custom="readingOrder {{index:1;}}">
                <Coords points="8,40 152,40 152,160 8,160"/>
                <Baseline points="10,100 150,100"/>
                <TextEquiv><Unicode>seconda</Unicode></TextEquiv>
              </TextLine>
              <TextLine id="line-3" custom="readingOrder {{index:2;}}">
                <Coords points="8,110 152,110 152,190 8,190"/>
                <Baseline points="10,150 150,150"/>
                <TextEquiv><Unicode>terza</Unicode></TextEquiv>
              </TextLine>
            </TextRegion>
          </Page>
        </PcGts>
        """,
        encoding="utf-8",
    )


def test_parser_preserves_order_and_suggests_act_groups(tmp_path: Path) -> None:
    """Leading paragraphs are continuations; anchors start new act groups."""
    _write_page(
        tmp_path,
        "page-01",
        [
            ("r1", True, "continuazione"),
            ("r2", False, "Numero due"),
            ("r3", True, "testo dell'atto"),
            ("r4", True, "seguito"),
            ("r5", False, "Numero tre"),
        ],
    )

    project = PageXmlService().load_project(tmp_path)
    regions = project.pages[0].regions

    assert project.line_count == 5
    assert [region.order for region in regions] == [1, 2, 3, 4, 5]
    assert regions[0].suggested_act_id.endswith("-continuation")
    assert regions[1].suggested_act_id.endswith("-act-01")
    assert regions[2].suggested_act_id == regions[1].suggested_act_id
    assert regions[3].suggested_act_id == regions[1].suggested_act_id
    assert regions[4].suggested_act_id.endswith("-act-02")
    assert regions[2].lines[0].transkribus_text == "testo dell'atto"


def test_line_crop_uses_exact_textline_box_without_padding(
    tmp_path: Path,
) -> None:
    """The crop must match TextLine coordinates without added pixels."""
    _write_overlapping_multiline_page(tmp_path)
    service = PageXmlService()
    page = service.load_project(tmp_path).pages[0]

    crop = service.crop_line(page, page.lines[1])

    assert page.lines[1].bbox == (8, 40, 153, 161)
    assert crop.size == (145, 121)


def test_review_repository_separates_drafts_from_verified_text(
    tmp_path: Path,
) -> None:
    """AI text is never verified implicitly and explicit act IDs persist."""
    repository = GroundTruthRepository(tmp_path / "reviews.db3")
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    repository.save_line_review(
        dataset,
        "page-01",
        "line-01",
        suggestion="Gemma draft",
        verified_text="",
        status="draft",
    )
    draft = repository.get_line_review(dataset, "page-01", "line-01")
    repository.save_region_act(dataset, "page-01", "r1", "death-act-7")

    assert draft.suggestion == "Gemma draft"
    assert draft.status == "draft"
    assert repository.get_region_act(
        dataset, "page-01", "r1", "suggested"
    ) == "death-act-7"
    with pytest.raises(ValueError, match="cannot be empty"):
        repository.save_line_review(
            dataset,
            "page-01",
            "line-02",
            suggestion="",
            verified_text="",
            status="verified",
        )


def test_export_contains_only_verified_lines_and_keeps_sources_untouched(
    tmp_path: Path,
) -> None:
    """Verified lines export by whole page while original PAGE XML stays intact."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for index in range(1, 4):
        _write_page(
            dataset,
            f"page-{index:02d}",
            [("r1", False, f"unreliable {index}")],
        )
    service = PageXmlService()
    project = service.load_project(dataset)
    repository = GroundTruthRepository(tmp_path / "reviews.db3")
    for index, page in enumerate(project.pages, start=1):
        repository.save_line_review(
            project.root,
            page.id,
            page.lines[0].id,
            suggestion=f"suggestion {index}",
            verified_text=f"città numero {index}",
            status="verified",
        )
    original_xml = project.pages[0].xml_path.read_text(encoding="utf-8")
    exporter = TrainingExportService(tmp_path / "results", service, repository)

    result = exporter.export(project, exclude_first_page=False)

    assert result.verified_lines == 3
    assert (result.training_pages, result.validation_pages, result.test_pages) == (
        1,
        1,
        1,
    )
    assert result.archive_path.is_file()
    assert len(list((result.directory / "crops").rglob("*.png"))) == 3
    assert len(list((result.directory / "crops").rglob("*.gt.txt"))) == 3
    assert project.pages[0].xml_path.read_text(encoding="utf-8") == original_xml
    corrected = (
        result.directory / "corrected_pagexml" / project.pages[0].xml_path.name
    ).read_text(encoding="utf-8")
    assert "città numero 1" in corrected
    assert "unreliable 1" not in corrected


def test_page_workflow_generates_sequentially_and_accepts_all_drafts(
    tmp_path: Path,
) -> None:
    """Page actions skip completed work, save drafts, and preserve verified truth."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _write_page(
        dataset,
        "page-01",
        [
            ("r1", False, "bad one"),
            ("r2", True, "bad two"),
            ("r3", True, "bad three"),
        ],
    )
    pagexml_service = PageXmlService()
    project = pagexml_service.load_project(dataset)
    page = project.pages[0]
    repository = GroundTruthRepository(tmp_path / "reviews.db3")
    first, second, third = page.lines
    repository.save_line_review(
        project.root,
        page.id,
        first.id,
        suggestion="Existing Gemma draft",
        verified_text="",
        status="draft",
    )
    repository.save_line_review(
        project.root,
        page.id,
        second.id,
        suggestion="Old suggestion",
        verified_text="Correct human text",
        status="verified",
    )
    gateway = _FakeTranscriptionGateway()
    workflow = PageGroundTruthService(repository, pagexml_service, gateway)

    generation = workflow.generate_page_suggestions(
        project,
        page,
        provider="Ollama",
        model="gemma4:31b-cloud",
        base_url="http://localhost:11434",
        api_key="",
        skip_existing=True,
    )
    verification = workflow.verify_page_suggestions(project, page)

    assert gateway.calls == 1
    assert generation.generated_lines == 1
    assert generation.skipped_lines == 2
    assert generation.failed_lines == 0
    assert repository.get_line_review(
        project.root, page.id, third.id
    ).suggestion == "Gemma line 1"
    assert verification.verified_lines == 2
    assert verification.skipped_lines == 1
    assert repository.get_line_review(
        project.root, page.id, first.id
    ).verified_text == "Existing Gemma draft"
    assert repository.get_line_review(
        project.root, page.id, second.id
    ).verified_text == "Correct human text"


def test_single_verification_accepts_gemma_when_operator_text_is_blank(
    tmp_path: Path,
) -> None:
    """The operator can verify a generated suggestion without retyping it."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _write_page(dataset, "page-01", [("r1", False, "bad draft")])
    pagexml_service = PageXmlService()
    project = pagexml_service.load_project(dataset)
    page = project.pages[0]
    line = page.lines[0]
    repository = GroundTruthRepository(tmp_path / "reviews.db3")
    workflow = PageGroundTruthService(
        repository,
        pagexml_service,
        _FakeTranscriptionGateway(),
    )

    review = workflow.save_review(
        project,
        page,
        line,
        suggestion="Accepted Gemma text",
        operator_text="",
        mark_verified=True,
    )

    assert review.status == "verified"
    assert review.verified_text == "Accepted Gemma text"
