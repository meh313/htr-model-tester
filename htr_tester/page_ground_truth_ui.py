"""Gradio tab for PAGE XML transcription review and Kraken export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
from PIL import Image

from .ground_truth_repository import GroundTruthRepository
from .ollama_service import OllamaTranscriptionService
from .openrouter_service import OpenRouterTranscriptionService
from .page_ground_truth_service import PageGroundTruthService
from .pagexml_domain import (
    PageXmlLine,
    PageXmlPage,
    PageXmlProject,
    PageXmlRegion,
)
from .pagexml_service import PageXmlService
from .path_service import pick_windows_directory, resolve_existing_directory
from .training_export_service import TrainingExportService
from .vision_transcription_service import VisionTranscriptionService

_DEFAULT_OLLAMA_URL = "http://localhost:11434"
_DEFAULT_OLLAMA_MODEL = "gemma4:31b-cloud"


def build_page_ground_truth_tab(project_root: Path) -> None:
    """Build the PAGE Ground Truth tab inside an existing ``gr.Tabs`` block."""
    database_path = project_root / "htr_runs.db3"
    pagexml_service = PageXmlService()
    repository = GroundTruthRepository(database_path)
    ollama_service = OllamaTranscriptionService()
    openrouter_service = OpenRouterTranscriptionService()
    vision_service = VisionTranscriptionService(
        ollama_service,
        openrouter_service,
    )
    workflow_service = PageGroundTruthService(
        repository,
        pagexml_service,
        vision_service,
    )
    export_service = TrainingExportService(
        project_root / "results",
        pagexml_service,
        repository,
    )

    def require_project(value: Any) -> PageXmlProject:
        if not isinstance(value, PageXmlProject):
            raise ValueError("Load a PAGE XML folder first.")
        return value

    def selected_model(
        provider: str,
        ollama_model: str | None,
        openrouter_model: str | None,
    ) -> str:
        """Return the model selected for the active provider."""
        if provider == "Ollama":
            model = ollama_model or ""
        elif provider == "OpenRouter":
            model = openrouter_model or ""
        else:
            raise ValueError(f"Unsupported transcription provider: {provider!r}")
        if not model.strip():
            raise ValueError(f"Choose a {provider} model first.")
        return model.strip()

    def change_provider(provider: str) -> tuple[Any, Any]:
        """Show only the configuration controls for the selected provider."""
        return (
            gr.Column(visible=provider == "Ollama"),
            gr.Column(visible=provider == "OpenRouter"),
        )

    def refresh_ollama_models(
        base_url: str,
        current_model: str | None,
    ) -> tuple[Any, str]:
        """Load the selectable model names from the configured Ollama server."""
        try:
            models = ollama_service.list_models(base_url=base_url)
            choices = [(model.name, model.id) for model in models]
            ids = {model.id for model in models}
            selected = current_model if current_model in ids else models[0].id
            return (
                gr.Dropdown(choices=choices, value=selected),
                f"Loaded {len(models)} Ollama models.",
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def refresh_openrouter_models(
        current_model: str | None,
    ) -> tuple[Any, str]:
        """Load OpenRouter models compatible with image-to-text requests."""
        try:
            models = openrouter_service.list_vision_models()
            choices = [
                (f"{model.name} · {model.id}", model.id) for model in models
            ]
            ids = {model.id for model in models}
            selected = current_model if current_model in ids else models[0].id
            return (
                gr.Dropdown(choices=choices, value=selected),
                f"Loaded {len(models)} OpenRouter vision models.",
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def summary(project: PageXmlProject) -> str:
        stats = repository.stats(project)
        remaining = stats.total_lines - stats.verified_lines
        return (
            f"### Review progress\n\n"
            f"**Pages:** {len(project.pages)} · **Regions:** {project.region_count} · "
            f"**Lines:** {project.line_count}  \n"
            f"**Verified:** {stats.verified_lines} · **Drafts:** {stats.drafted_lines} "
            f"· **Remaining:** {remaining}"
        )

    def page_choices(project: PageXmlProject) -> list[tuple[str, str]]:
        return [
            (
                f"{index:02d} · {page.id} · {len(page.regions)} regions · "
                f"{len(page.lines)} lines",
                page.id,
            )
            for index, page in enumerate(project.pages, start=1)
        ]

    def region_choices(
        project: PageXmlProject,
        page: PageXmlPage,
    ) -> list[tuple[str, str]]:
        acts = repository.get_page_act_ids(project, page.id)
        return [
            (
                f"R{region.order} · {acts[region.id]} · "
                f"{'paragraph' if region.is_paragraph else 'anchor'} · "
                f"{len(region.lines)} lines",
                region.id,
            )
            for region in page.regions
        ]

    def line_choices(
        project: PageXmlProject,
        page: PageXmlPage,
        region: PageXmlRegion,
    ) -> list[tuple[str, str]]:
        choices: list[tuple[str, str]] = []
        for line in region.lines:
            review = repository.get_line_review(project.root, page.id, line.id)
            marker = {"verified": "✓", "draft": "●"}.get(review.status, "○")
            draft = review.verified_text or review.suggestion or line.transkribus_text
            compact = " ".join(draft.split())[:70]
            choices.append(
                (f"{marker} L{line.order:02d} · {compact or '[empty]'}", line.id)
            )
        return choices

    def line_table(
        project: PageXmlProject,
        page: PageXmlPage,
        region: PageXmlRegion,
    ) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for line in region.lines:
            review = repository.get_line_review(project.root, page.id, line.id)
            rows.append(
                {
                    "Line": line.order,
                    "Line ID": line.id,
                    "Transkribus": line.transkribus_text,
                    "Model suggestion": review.suggestion,
                    "Verified": review.verified_text,
                    "Status": review.status,
                }
            )
        return pd.DataFrame(rows)

    def selected_line(region: PageXmlRegion, line_id: str) -> PageXmlLine:
        for line in region.lines:
            if line.id == line_id:
                return line
        raise ValueError(f"Line {line_id!r} was not found in region {region.id}.")

    def line_values(
        project: PageXmlProject,
        page: PageXmlPage,
        region: PageXmlRegion,
        line_id: str,
    ) -> tuple[Image.Image, str, str, str, str]:
        line = selected_line(region, line_id)
        review = repository.get_line_review(project.root, page.id, line.id)
        status = (
            f"**{review.status.title()}** · Page `{page.id}` · "
            f"Region {region.order} · Line {line.order}/{len(region.lines)}"
        )
        return (
            pagexml_service.crop_line(page, line),
            line.transkribus_text,
            review.suggestion,
            review.verified_text,
            status,
        )

    def browse_folder(current_folder: str | None) -> str:
        """Fill the folder field from a native Windows directory dialog."""
        try:
            selected = pick_windows_directory()
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        if selected:
            return selected
        return current_folder or ""

    def load_folder(folder: str) -> tuple[Any, ...]:
        try:
            project = pagexml_service.load_project(resolve_existing_directory(folder))
            page = project.pages[0]
            region = page.regions[0]
            line = region.lines[0]
            acts = repository.get_page_act_ids(project, page.id)
            values = line_values(project, page, region, line.id)
            return (
                project,
                summary(project),
                gr.Dropdown(choices=page_choices(project), value=page.id),
                pagexml_service.render_page_overlay(page, acts),
                f"**Source:** `{page.image_path.name}` · PAGE XML `{page.xml_path.name}`",
                gr.Dropdown(choices=region_choices(project, page), value=region.id),
                pagexml_service.crop_region(page, region),
                acts[region.id],
                "Paragraph" if region.is_paragraph else "Act anchor / heading",
                gr.Dropdown(choices=line_choices(project, page, region), value=line.id),
                *values,
                line_table(project, page, region),
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def change_page(project_value: Any, page_id: str) -> tuple[Any, ...]:
        try:
            project = require_project(project_value)
            page = project.page(page_id)
            region = page.regions[0]
            line = region.lines[0]
            acts = repository.get_page_act_ids(project, page.id)
            values = line_values(project, page, region, line.id)
            return (
                pagexml_service.render_page_overlay(page, acts),
                f"**Source:** `{page.image_path.name}` · PAGE XML `{page.xml_path.name}`",
                gr.Dropdown(choices=region_choices(project, page), value=region.id),
                pagexml_service.crop_region(page, region),
                acts[region.id],
                "Paragraph" if region.is_paragraph else "Act anchor / heading",
                gr.Dropdown(choices=line_choices(project, page, region), value=line.id),
                *values,
                line_table(project, page, region),
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def change_region(
        project_value: Any,
        page_id: str,
        region_id: str,
    ) -> tuple[Any, ...]:
        try:
            project = require_project(project_value)
            page = project.page(page_id)
            region = page.region(region_id)
            line = region.lines[0]
            act_id = repository.get_region_act(
                project.root,
                page.id,
                region.id,
                region.suggested_act_id,
            )
            values = line_values(project, page, region, line.id)
            return (
                pagexml_service.crop_region(page, region),
                act_id,
                "Paragraph" if region.is_paragraph else "Act anchor / heading",
                gr.Dropdown(choices=line_choices(project, page, region), value=line.id),
                *values,
                line_table(project, page, region),
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def change_line(
        project_value: Any,
        page_id: str,
        region_id: str,
        line_id: str,
    ) -> tuple[Image.Image, str, str, str, str]:
        try:
            project = require_project(project_value)
            page = project.page(page_id)
            region = page.region(region_id)
            return line_values(project, page, region, line_id)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def save_act(
        project_value: Any,
        page_id: str,
        region_id: str,
        act_id: str,
    ) -> tuple[str, Image.Image, Any]:
        try:
            project = require_project(project_value)
            page = project.page(page_id)
            repository.save_region_act(project.root, page.id, region_id, act_id)
            acts = repository.get_page_act_ids(project, page.id)
            return (
                f"Saved `{acts[region_id]}` for region `{region_id}`.",
                pagexml_service.render_page_overlay(page, acts),
                gr.Dropdown(choices=region_choices(project, page), value=region_id),
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def generate_suggestion(
        project_value: Any,
        page_id: str,
        region_id: str,
        line_id: str,
        provider: str,
        ollama_model: str | None,
        openrouter_model: str | None,
        base_url: str,
        openrouter_api_key: str,
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[str, str, str, pd.DataFrame, Any]:
        try:
            project = require_project(project_value)
            page = project.page(page_id)
            region = page.region(region_id)
            line = selected_line(region, line_id)
            model = selected_model(provider, ollama_model, openrouter_model)
            progress(0.1, desc="Preparing region and target-line images")
            review = repository.get_line_review(project.root, page.id, line.id)
            progress(0.25, desc=f"Asking {model}")
            suggestion = vision_service.transcribe(
                line_image=pagexml_service.crop_line(page, line),
                region_image=pagexml_service.crop_region(page, region),
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=openrouter_api_key,
                existing_text=line.transkribus_text,
            )
            repository.save_line_review(
                project.root,
                page.id,
                line.id,
                suggestion=suggestion,
                verified_text=review.verified_text,
                status=review.status if review.status == "verified" else "draft",
            )
            progress(1.0, desc="Draft saved; human verification still required")
            return (
                suggestion,
                "**Draft saved.** Model output is not training truth until verified.",
                summary(project),
                line_table(project, page, region),
                gr.Dropdown(
                    choices=line_choices(project, page, region), value=line.id
                ),
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def generate_page_suggestions(
        project_value: Any,
        page_id: str,
        region_id: str,
        line_id: str,
        provider: str,
        ollama_model: str | None,
        openrouter_model: str | None,
        base_url: str,
        openrouter_api_key: str,
        skip_existing: bool,
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[Any, ...]:
        """Generate model drafts for the current page in reading order."""
        try:
            project = require_project(project_value)
            page = project.page(page_id)
            model = selected_model(provider, ollama_model, openrouter_model)

            def report(current: int, total: int, message: str) -> None:
                """Forward service progress to Gradio's progress display."""
                progress((current, total), desc=message)

            result = workflow_service.generate_page_suggestions(
                project,
                page,
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=openrouter_api_key,
                skip_existing=skip_existing,
                on_progress=report,
            )
            region = page.region(region_id)
            values = line_values(project, page, region, line_id)
            error_note = ""
            if result.errors:
                preview = "  \n".join(result.errors[:3])
                extra = len(result.errors) - 3
                error_note = f"\n\n**Errors:**  \n{preview}"
                if extra > 0:
                    error_note += f"  \n...and {extra} more."
            status = (
                "### Page generation complete\n\n"
                f"**Generated:** {result.generated_lines} · "
                f"**Skipped:** {result.skipped_lines} · "
                f"**Failed:** {result.failed_lines} · "
                f"**Not processed:** {result.unprocessed_lines}"
                f"{error_note}"
            )
            return (
                status,
                summary(project),
                gr.Dropdown(
                    choices=line_choices(project, page, region), value=line_id
                ),
                *values,
                line_table(project, page, region),
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def save_review(
        project_value: Any,
        page_id: str,
        region_id: str,
        line_id: str,
        suggestion: str,
        verified_text: str,
        mark_verified: bool,
    ) -> tuple[Any, ...]:
        try:
            project = require_project(project_value)
            page = project.page(page_id)
            region = page.region(region_id)
            line = selected_line(region, line_id)
            workflow_service.save_review(
                project,
                page,
                line,
                suggestion=suggestion,
                operator_text=verified_text,
                mark_verified=mark_verified,
            )
            next_line = line
            if mark_verified and line.order < len(region.lines):
                next_line = region.lines[line.order]
            values = line_values(project, page, region, next_line.id)
            return (
                gr.Dropdown(
                    choices=line_choices(project, page, region), value=next_line.id
                ),
                *values,
                summary(project),
                line_table(project, page, region),
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def verify_page_suggestions(
        project_value: Any,
        page_id: str,
        region_id: str,
        line_id: str,
    ) -> tuple[Any, ...]:
        """Accept every available model/operator draft on the current page."""
        try:
            project = require_project(project_value)
            page = project.page(page_id)
            result = workflow_service.verify_page_suggestions(project, page)
            region = page.region(region_id)
            values = line_values(project, page, region, line_id)
            status = (
                "### Page verification complete\n\n"
                f"**Newly verified:** {result.verified_lines} · "
                f"**Skipped (already verified or no draft):** {result.skipped_lines}"
            )
            return (
                status,
                summary(project),
                gr.Dropdown(
                    choices=line_choices(project, page, region), value=line_id
                ),
                *values,
                line_table(project, page, region),
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def export_verified(
        project_value: Any,
        exclude_first_page: bool,
    ) -> tuple[str, str]:
        try:
            project = require_project(project_value)
            result = export_service.export(
                project,
                exclude_first_page=exclude_first_page,
            )
            return (
                f"### Export complete\n\n"
                f"**Verified lines:** {result.verified_lines}  \n"
                f"**Page split:** {result.training_pages} train · "
                f"{result.validation_pages} validation · {result.test_pages} test  \n"
                f"**Folder:** `{result.directory}`",
                str(result.archive_path),
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def save_draft(
        project_value: Any,
        page_id: str,
        region_id: str,
        line_id: str,
        suggestion: str,
        verified_text: str,
    ) -> tuple[Any, ...]:
        """Persist editable work without making it eligible for training."""
        return save_review(
            project_value,
            page_id,
            region_id,
            line_id,
            suggestion,
            verified_text,
            False,
        )

    def verify_and_next(
        project_value: Any,
        page_id: str,
        region_id: str,
        line_id: str,
        suggestion: str,
        verified_text: str,
    ) -> tuple[Any, ...]:
        """Mark one human-checked line verified and advance within its region."""
        return save_review(
            project_value,
            page_id,
            region_id,
            line_id,
            suggestion,
            verified_text,
            True,
        )

    table_headers = [
        "Line",
        "Line ID",
        "Transkribus",
        "Model suggestion",
        "Verified",
        "Status",
    ]
    with gr.Tab("PAGE Ground Truth"):
        project_state = gr.State(value=None)
        gr.HTML(
            """
            <div class="tab-intro">
              <h2>Prepare verified PAGE XML ground truth</h2>
              <p>Reuse Transkribus regions and baselines, group regions into
              death acts, obtain vision-model drafts, verify every line, and export
              page-safe Kraken training data.</p>
            </div>
            """
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="panel-card"):
                gr.HTML('<div class="panel-title">1 · Transkribus export</div>')
                dataset_folder = gr.Textbox(
                    label="Folder containing paired JPG and PAGE XML files",
                    placeholder="Use Browse folder… or paste a Windows/WSL path",
                )
                browse_button = gr.Button(
                    "Browse folder…",
                    elem_classes="action-button",
                )
                load_button = gr.Button(
                    "Load PAGE XML project",
                    variant="primary",
                    elem_classes="action-button",
                )
            with gr.Column(scale=4, elem_classes="panel-card"):
                gr.HTML('<div class="panel-title">2 · Vision transcription provider</div>')
                transcription_provider = gr.Radio(
                    choices=["Ollama", "OpenRouter"],
                    value="Ollama",
                    label="Provider",
                )
                with gr.Column(visible=True) as ollama_controls:
                    ollama_model = gr.Dropdown(
                        choices=[_DEFAULT_OLLAMA_MODEL],
                        value=_DEFAULT_OLLAMA_MODEL,
                        label="Ollama model",
                        filterable=True,
                        allow_custom_value=True,
                    )
                    refresh_ollama_button = gr.Button(
                        "Refresh Ollama models",
                        size="sm",
                    )
                    ollama_catalog_status = gr.Markdown(
                        "Refresh to read models from the configured Ollama endpoint."
                    )
                    ollama_url = gr.Textbox(
                        value=_DEFAULT_OLLAMA_URL,
                        label="Ollama URL",
                        info="The local signed-in endpoint can route Ollama cloud models.",
                    )
                with gr.Column(visible=False) as openrouter_controls:
                    openrouter_model = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="OpenRouter vision model",
                        info="Search by model name or provider after refreshing.",
                        filterable=True,
                        allow_custom_value=True,
                    )
                    refresh_openrouter_button = gr.Button(
                        "Load OpenRouter vision models",
                        size="sm",
                    )
                    openrouter_catalog_status = gr.Markdown(
                        "Only models that accept images and return text are listed."
                    )
                    openrouter_api_key = gr.Textbox(
                        value="",
                        type="password",
                        label="OpenRouter API key",
                        info=(
                            "Used only for requests and never stored. Leave blank to use "
                            "OPENROUTER_API_KEY from WSL."
                        ),
                    )
        project_summary = gr.Markdown(
            "Load a PAGE XML export to begin.", elem_classes="metric-card"
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                page_selector = gr.Dropdown(label="Page", choices=[])
                page_status = gr.Markdown("No page loaded.")
                page_overlay = gr.Image(
                    label="Ordered regions, acts, and baselines",
                    interactive=False,
                    height=610,
                )
            with gr.Column(scale=4):
                region_selector = gr.Dropdown(label="Region", choices=[])
                with gr.Row():
                    act_id = gr.Textbox(label="Act ID")
                    paragraph_type = gr.Textbox(
                        label="Region role", interactive=False
                    )
                save_act_button = gr.Button("Save act assignment", size="sm")
                act_status = gr.Markdown(
                    "Act IDs are suggested from ordered anchor/paragraph regions."
                )
                region_crop = gr.Image(
                    label="Selected region context",
                    interactive=False,
                    height=420,
                )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="panel-card"):
                gr.HTML('<div class="panel-title">3 · Exact target line</div>')
                line_selector = gr.Dropdown(label="Line", choices=[])
                line_status = gr.Markdown("Select a line.", elem_classes="status-card")
                line_crop = gr.Image(
                    label="Target baseline crop",
                    interactive=False,
                    height=230,
                )
                generate_button = gr.Button(
                    "Generate transcription draft",
                    variant="secondary",
                    elem_classes="action-button",
                )
                skip_existing_drafts = gr.Checkbox(
                    value=True,
                    label="Skip lines that already have a model draft",
                )
                generate_page_button = gr.Button(
                    "Generate all model drafts on this page",
                    variant="primary",
                    elem_classes="action-button",
                )
            with gr.Column(scale=4, elem_classes="panel-card"):
                gr.HTML('<div class="panel-title">4 · Human verification</div>')
                transkribus_text = gr.Textbox(
                    label="Transkribus draft · read-only",
                    interactive=False,
                    lines=2,
                )
                gemma_suggestion = gr.Textbox(
                    label="Model suggestion · never exported directly",
                    lines=3,
                )
                verified_text = gr.Textbox(
                    label="Operator-verified transcription",
                    lines=3,
                    info="Optional: leave blank to accept the model suggestion directly.",
                )
                with gr.Row():
                    save_draft_button = gr.Button("Save draft")
                    verify_button = gr.Button(
                        "Accept / verify & next",
                        variant="primary",
                    )
                verify_page_button = gr.Button(
                    "Accept all model drafts on this page",
                    variant="primary",
                    elem_classes="action-button",
                )
        page_batch_status = gr.Markdown(
            "Page-wide actions run only when you click them and preserve already verified lines.",
            elem_classes="status-card",
        )
        review_table = gr.Dataframe(
            value=pd.DataFrame(columns=table_headers),
            headers=table_headers,
            datatype=["number", "str", "str", "str", "str", "str"],
            interactive=False,
            label="Lines in selected region",
            wrap=True,
            max_height=480,
            buttons=["copy", "fullscreen"],
            show_search="search",
            elem_classes="dataframe-wrap",
        )
        with gr.Accordion(
            "Export operator-verified Kraken training data",
            open=False,
            elem_classes="advanced-panel",
        ):
            exclude_first_page = gr.Checkbox(
                value=True,
                label="Exclude the first page (cover page)",
            )
            export_button = gr.Button(
                "Export verified lines",
                variant="primary",
                elem_classes="action-button",
            )
            export_status = gr.Markdown(
                "Only lines marked Verified will be included."
            )
            export_archive = gr.File(label="Kraken-ready ZIP")

        load_outputs = [
            project_state,
            project_summary,
            page_selector,
            page_overlay,
            page_status,
            region_selector,
            region_crop,
            act_id,
            paragraph_type,
            line_selector,
            line_crop,
            transkribus_text,
            gemma_suggestion,
            verified_text,
            line_status,
            review_table,
        ]
        browse_button.click(
            fn=browse_folder,
            inputs=dataset_folder,
            outputs=dataset_folder,
            concurrency_limit=1,
        )
        load_button.click(
            fn=load_folder,
            inputs=dataset_folder,
            outputs=load_outputs,
            concurrency_limit=1,
        )
        transcription_provider.change(
            fn=change_provider,
            inputs=transcription_provider,
            outputs=[ollama_controls, openrouter_controls],
            concurrency_limit=1,
        )
        refresh_ollama_button.click(
            fn=refresh_ollama_models,
            inputs=[ollama_url, ollama_model],
            outputs=[ollama_model, ollama_catalog_status],
            concurrency_limit=1,
        )
        refresh_openrouter_button.click(
            fn=refresh_openrouter_models,
            inputs=openrouter_model,
            outputs=[openrouter_model, openrouter_catalog_status],
            concurrency_limit=1,
        )
        page_selector.change(
            fn=change_page,
            inputs=[project_state, page_selector],
            outputs=load_outputs[3:],
            concurrency_limit=1,
        )
        region_selector.change(
            fn=change_region,
            inputs=[project_state, page_selector, region_selector],
            outputs=load_outputs[6:],
            concurrency_limit=1,
        )
        line_selector.change(
            fn=change_line,
            inputs=[project_state, page_selector, region_selector, line_selector],
            outputs=[
                line_crop,
                transkribus_text,
                gemma_suggestion,
                verified_text,
                line_status,
            ],
            concurrency_limit=1,
        )
        save_act_button.click(
            fn=save_act,
            inputs=[project_state, page_selector, region_selector, act_id],
            outputs=[act_status, page_overlay, region_selector],
            concurrency_limit=1,
        )
        generate_button.click(
            fn=generate_suggestion,
            inputs=[
                project_state,
                page_selector,
                region_selector,
                line_selector,
                transcription_provider,
                ollama_model,
                openrouter_model,
                ollama_url,
                openrouter_api_key,
            ],
            outputs=[
                gemma_suggestion,
                line_status,
                project_summary,
                review_table,
                line_selector,
            ],
            concurrency_limit=1,
        )
        page_review_outputs = [
            page_batch_status,
            project_summary,
            line_selector,
            line_crop,
            transkribus_text,
            gemma_suggestion,
            verified_text,
            line_status,
            review_table,
        ]
        generate_page_button.click(
            fn=generate_page_suggestions,
            inputs=[
                project_state,
                page_selector,
                region_selector,
                line_selector,
                transcription_provider,
                ollama_model,
                openrouter_model,
                ollama_url,
                openrouter_api_key,
                skip_existing_drafts,
            ],
            outputs=page_review_outputs,
            concurrency_limit=1,
        )
        review_outputs = [
            line_selector,
            line_crop,
            transkribus_text,
            gemma_suggestion,
            verified_text,
            line_status,
            project_summary,
            review_table,
        ]
        save_draft_button.click(
            fn=save_draft,
            inputs=[
                project_state,
                page_selector,
                region_selector,
                line_selector,
                gemma_suggestion,
                verified_text,
            ],
            outputs=review_outputs,
            concurrency_limit=1,
        )
        verify_button.click(
            fn=verify_and_next,
            inputs=[
                project_state,
                page_selector,
                region_selector,
                line_selector,
                gemma_suggestion,
                verified_text,
            ],
            outputs=review_outputs,
            concurrency_limit=1,
        )
        verify_page_button.click(
            fn=verify_page_suggestions,
            inputs=[
                project_state,
                page_selector,
                region_selector,
                line_selector,
            ],
            outputs=page_review_outputs,
            concurrency_limit=1,
        )
        export_button.click(
            fn=export_verified,
            inputs=[project_state, exclude_first_page],
            outputs=[export_status, export_archive],
            concurrency_limit=1,
        )
