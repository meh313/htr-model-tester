"""Gradio user interface for local HTR recognition and evaluation."""

from __future__ import annotations

import html
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import gradio as gr
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps

from .domain import (
    BatchEvaluation,
    ModelInfo,
    PageRecognitionResult,
    RecognitionResult,
)
from .metrics import NORMALIZATION_FORMS, calculate_error_metrics
from .model_repository import FilesystemModelRepository
from .page_ground_truth_ui import build_page_ground_truth_tab
from .path_service import (
    resolve_existing_directory,
    resolve_existing_file,
)
from .recognition_service import RecognitionService
from .run_history import RunHistoryRepository
from .run_replay_service import RunReplayService

APP_CSS = """
.gradio-container {
  max-width: 1680px !important;
  padding: 18px 24px 42px !important;
}
.app-hero {
  border: 1px solid var(--border-color-primary);
  border-radius: 16px;
  padding: 18px 20px;
  margin-bottom: 10px;
  background:
    radial-gradient(circle at 88% 12%, rgba(37, 99, 235, .16), transparent 30%),
    linear-gradient(125deg, rgba(37, 99, 235, .10), rgba(15, 23, 42, .025));
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
}
.hero-copy { min-width: 0; }
.hero-eyebrow {
  color: var(--primary-500);
  font-size: 11px;
  font-weight: 750;
  letter-spacing: .13em;
  text-transform: uppercase;
}
.app-hero h1 {
  font-size: clamp(1.55rem, 2vw, 2rem);
  line-height: 1.15;
  margin: .2rem 0 .32rem;
}
.app-hero p {
  color: var(--body-text-color-subdued);
  margin: 0;
  max-width: 760px;
}
.hero-path {
  background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary);
  border-radius: 11px;
  color: var(--body-text-color-subdued);
  flex: 0 1 470px;
  font-size: 12px;
  line-height: 1.45;
  padding: 9px 12px;
}
.hero-path code {
  color: var(--body-text-color);
  display: block;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.toolbar {
  align-items: center !important;
  background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary);
  border-radius: 12px;
  gap: 10px !important;
  margin-bottom: 12px;
  padding: 6px 8px;
}
.model-status {
  align-items: center;
  display: flex;
  min-height: 34px;
  padding: 0 8px;
}
.model-status p { margin: 0 !important; }
.compact-button { flex: 0 0 auto !important; min-width: 130px !important; }
.workbench-tabs > .tab-nav {
  background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary);
  border-radius: 12px;
  gap: 4px;
  margin-bottom: 12px;
  padding: 5px;
}
.workbench-tabs > .tab-nav button {
  border: 0 !important;
  border-radius: 8px !important;
  padding: 8px 14px !important;
}
.workbench-tabs > .tab-nav button.selected {
  background: var(--primary-500) !important;
  color: white !important;
}
.tab-intro {
  border-left: 3px solid var(--primary-500);
  color: var(--body-text-color-subdued);
  margin: 2px 0 12px;
  padding: 2px 0 2px 12px;
}
.tab-intro h2 {
  color: var(--body-text-color);
  font-size: 1.12rem;
  margin: 0 0 2px;
}
.tab-intro p { margin: 0 !important; }
.panel-card {
  background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary);
  border-radius: 14px;
  padding: 12px !important;
}
.panel-title {
  color: var(--body-text-color);
  font-size: .78rem;
  font-weight: 750;
  letter-spacing: .06em;
  margin: 1px 2px 9px;
  text-transform: uppercase;
}
.metric-card, .status-card {
  border: 1px solid var(--border-color-primary);
  border-left: 4px solid var(--primary-500);
  border-radius: 12px;
  padding: 10px 13px;
}
.metric-card p, .status-card p { margin: .2rem 0 !important; }
.action-button { min-height: 44px !important; }
.advanced-panel {
  border: 1px solid var(--border-color-primary) !important;
  border-radius: 11px !important;
  margin-top: 4px;
}
.advanced-panel > button {
  color: var(--body-text-color-subdued) !important;
  font-size: .86rem !important;
  min-height: 38px !important;
}
.results-tabs > .tab-nav {
  border-bottom: 1px solid var(--border-color-primary);
  gap: 14px;
}
.results-tabs > .tab-nav button {
  font-size: .86rem !important;
  padding: 8px 2px !important;
}
[data-testid="block-label"] {
  background: var(--block-background-fill) !important;
  border: 1px solid var(--border-color-primary) !important;
  border-radius: 7px !important;
  box-shadow: none !important;
  color: var(--body-text-color) !important;
  font-size: .74rem !important;
  font-weight: 700 !important;
  padding: 3px 7px !important;
}
.dataframe-wrap table { font-size: .84rem !important; }
.history-table table td:nth-child(5) {
  max-width: 240px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.muted-note { color: var(--body-text-color-subdued); }
@media (max-width: 820px) {
  .gradio-container { padding: 10px 10px 28px !important; }
  .app-hero { align-items: flex-start; flex-direction: column; }
  .hero-path { flex-basis: auto; width: 100%; }
  .workbench-tabs > .tab-nav { overflow-x: auto; }
}
"""


def _friendly_model_label(model: ModelInfo) -> str:
    """Return a compact, human-friendly dropdown label for a model file."""
    stem = model.path.stem
    lowered = stem.lower()
    checkpoint = ""
    prefix = stem
    if lowered.startswith("mccatmus_italian_mix_v1_"):
        checkpoint = stem[len("McCATMuS_Italian_mix_v1_") :]
        prefix = "McCATMuS Italian - Mix v1"
    elif lowered.startswith("mccatmus_italian_smoke_"):
        checkpoint = stem[len("McCATMuS_Italian_smoke_") :]
        prefix = "McCATMuS Italian - Smoke"
    else:
        prefix = stem.replace("_", " ").replace("-", " ").strip()

    checkpoint_text = f" - Checkpoint {checkpoint}" if checkpoint else ""
    size_text = f"{model.size_bytes / 1_048_576:.1f} MB"
    return f"{prefix}{checkpoint_text} - {size_text}"


def _model_choices(
    repository: FilesystemModelRepository,
) -> tuple[list[tuple[str, str]], str | None]:
    models = repository.list_models()
    choices = [
        (
            _friendly_model_label(model),
            str(model.path),
        )
        for model in models
    ]
    default = choices[0][1] if choices else None
    return choices, default


def _selected_model(selection: str | None, custom_path: str | None) -> Path:
    """Resolve a selected model while accepting an empty optional custom path."""
    if custom_path and custom_path.strip():
        return resolve_existing_file(custom_path, expected_suffix=".mlmodel")
    if not selection:
        raise ValueError("Select a discovered model or provide a custom path.")
    return resolve_existing_file(selection, expected_suffix=".mlmodel")


def _optional_model_path(value: str | None) -> Path | None:
    """Resolve an optional model path, treating a missing textbox value as empty."""
    if not value or not value.strip():
        return None
    return resolve_existing_file(value, expected_suffix=".mlmodel")


def _metric_markdown(
    result: RecognitionResult,
    ground_truth: str,
    normalization: str,
    case_sensitive: bool,
    device: str,
) -> str:
    confidence = (
        "n/a"
        if result.mean_confidence is None
        else f"{result.mean_confidence * 100:.2f}%"
    )
    lines = [
        f"**Model:** `{result.model_path.name}`",
        f"**Device:** `{device}` · **Time:** {result.elapsed_seconds:.3f} s "
        f"· **Mean confidence:** {confidence}",
    ]
    if ground_truth.strip():
        metrics = calculate_error_metrics(
            ground_truth,
            result.prediction,
            normalization=normalization,
            case_sensitive=case_sensitive,
        )
        lines.append(
            f"**CER:** {metrics.cer * 100:.2f}% "
            f"({metrics.character_errors}/{metrics.character_count}) · "
            f"**WER:** {metrics.wer * 100:.2f}% "
            f"({metrics.word_errors}/{metrics.word_count})"
        )
    else:
        lines.append("*Add verified ground truth to calculate CER and WER.*")
    return "\n\n".join(lines)


def _confidence_table(result: RecognitionResult) -> pd.DataFrame:
    rows = []
    for index, character in enumerate(result.prediction):
        confidence = (
            result.character_confidences[index]
            if index < len(result.character_confidences)
            else None
        )
        rows.append(
            {
                "Index": index + 1,
                "Character": character,
                "Confidence %": (
                    None if confidence is None else round(confidence * 100, 2)
                ),
            }
        )
    return pd.DataFrame(rows, columns=["Index", "Character", "Confidence %"])


def _page_table(result: PageRecognitionResult) -> pd.DataFrame:
    """Build one summary row per BLLA line in reading order."""
    return pd.DataFrame(
        [
            {
                "Line": line.index,
                "Prediction": line.prediction,
                "Confidence %": (
                    None
                    if line.mean_confidence is None
                    else round(line.mean_confidence * 100, 2)
                ),
                "Crop box": ", ".join(str(value) for value in line.bbox),
            }
            for line in result.lines
        ]
    )


def _page_summary(result: PageRecognitionResult, device: str) -> str:
    """Format page-level segmentation and recognition statistics."""
    confidence = (
        "n/a"
        if result.mean_confidence is None
        else f"{result.mean_confidence * 100:.2f}%"
    )
    return (
        f"### Page recognition complete\n\n"
        f"**Model:** `{result.model_path.name}` · **Device:** `{device}`  \n"
        f"**Lines detected:** {len(result.lines)} · "
        f"**Mean confidence:** {confidence}  \n"
        f"**BLLA segmentation:** {result.segmentation_seconds:.2f} s · "
        f"**HTR recognition:** {result.recognition_seconds:.2f} s · "
        f"**Total:** {result.elapsed_seconds:.2f} s"
    )


def _page_visuals(
    result: PageRecognitionResult,
) -> tuple[Image.Image, list[tuple[Image.Image, str]]]:
    """Render numbered BLLA polygons and bounding-box line previews."""
    with Image.open(result.image_path) as source:
        page = ImageOps.exif_transpose(source).convert("RGB")

    overlay_layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    drawer = ImageDraw.Draw(overlay_layer)
    gallery: list[tuple[Image.Image, str]] = []
    for line in result.lines:
        if len(line.boundary) >= 3:
            drawer.polygon(
                line.boundary,
                fill=(14, 165, 233, 44),
                outline=(14, 165, 233, 230),
                width=3,
            )
        if len(line.baseline) >= 2:
            drawer.line(line.baseline, fill=(239, 68, 68, 255), width=3)

        label_position = (
            line.bbox[0] + 2,
            max(0, line.bbox[1] - 17),
        )
        label = str(line.index)
        label_bounds = drawer.textbbox(label_position, label)
        drawer.rectangle(label_bounds, fill=(250, 204, 21, 245))
        drawer.text(label_position, label, fill=(15, 23, 42, 255))

        confidence = (
            "n/a"
            if line.mean_confidence is None
            else f"{line.mean_confidence * 100:.1f}%"
        )
        caption = (
            f"{line.index:03d} · {confidence} · "
            f"{line.prediction or '[empty prediction]'}"
        )
        gallery.append((page.crop(line.bbox), caption))

    composited = Image.alpha_composite(
        page.convert("RGBA"),
        overlay_layer,
    ).convert("RGB")
    return composited, gallery


def _batch_table(evaluation: BatchEvaluation) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Image": str(row.image_path.relative_to(evaluation.dataset_path)),
                "Ground truth": row.ground_truth,
                "Prediction": row.recognition.prediction,
                "CER %": round(row.metrics.cer * 100, 3),
                "WER %": round(row.metrics.wer * 100, 3),
                "Confidence %": (
                    None
                    if row.recognition.mean_confidence is None
                    else round(row.recognition.mean_confidence * 100, 2)
                ),
                "Time (s)": round(row.recognition.elapsed_seconds, 3),
            }
            for row in evaluation.rows
        ]
    )


def _history_table(repository: RunHistoryRepository) -> pd.DataFrame:
    """Build a compact history table from the newest persisted runs."""
    rows = repository.list_runs()
    type_labels = {
        "whole_page": "Whole page",
        "single_crop": "Single crop",
        "compare_models": "Compare models",
        "evaluate_folder": "Folder evaluation",
    }
    status_labels = {"success": "Success", "failed": "Failed"}
    return pd.DataFrame(
        [
            {
                "ID": record.id,
                "UTC time": record.created_at.replace("T", " ").replace("+00:00", ""),
                "Type": type_labels.get(record.run_type, record.run_type),
                "Status": status_labels.get(record.status, record.status),
                "Input / dataset": (
                    Path(record.input_path or record.dataset_path or "").name
                    if record.input_path or record.dataset_path
                    else ""
                ),
                "Model(s)": ", ".join(Path(path).name for path in record.model_paths),
                "Lines": record.line_count,
                "Time (s)": (
                    None
                    if record.elapsed_seconds is None
                    else round(record.elapsed_seconds, 3)
                ),
                "Error": (record.error or "")[:160],
            }
            for record in rows
        ],
        columns=[
            "ID",
            "UTC time",
            "Type",
            "Status",
            "Input / dataset",
            "Model(s)",
            "Lines",
            "Time (s)",
            "Error",
        ],
    )


def build_app(model_root: Path) -> gr.Blocks:
    """Build the complete Gradio Blocks application without launching it."""
    project_root = Path(__file__).resolve().parent.parent
    repository = FilesystemModelRepository(model_root)
    service = RecognitionService(project_root / "results")
    history_repository = RunHistoryRepository(project_root / "htr_runs.db3")
    replay_service = RunReplayService(project_root / "run_assets")
    model_choices, default_model = _model_choices(repository)
    device_choices = [("CPU", "cpu")]
    default_device = "cpu"
    if torch.cuda.is_available():
        device_choices.insert(0, ("GPU · CUDA", "cuda:0"))
        default_device = "cuda:0"

    def refresh_models() -> tuple[Any, Any, Any, Any, str]:
        choices, default = _model_choices(repository)
        message = (
            f"**{len(choices)} models ready** · "
            f"CUDA **{'available' if torch.cuda.is_available() else 'unavailable'}**"
        )
        return (
            gr.Dropdown(choices=choices, value=default),
            gr.Dropdown(choices=choices, value=default),
            gr.Dropdown(
                choices=choices,
                value=[default] if default else [],
                multiselect=True,
            ),
            gr.Dropdown(choices=choices, value=default),
            message,
        )

    def recognize_whole_page(
        model_selection: str | None,
        custom_model_path: str | None,
        image_path: str | None,
        device: str,
        base_direction: str,
        custom_segmentation_path: str | None,
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[
        Image.Image,
        str,
        str,
        pd.DataFrame,
        list[tuple[Image.Image, str]],
    ]:
        selected_input = image_path
        selected_model = custom_model_path or model_selection
        try:
            if not image_path:
                raise ValueError("Upload a complete page image first.")
            model_path = _selected_model(model_selection, custom_model_path)
            segmentation_path = _optional_model_path(custom_segmentation_path)
            progress(0.05, desc="Loading BLLA and segmenting the page")
            result = service.recognize_page(
                image_path=Path(image_path),
                model_path=model_path,
                device=device,
                base_direction=base_direction,
                segmentation_model_path=segmentation_path,
            )
            progress(0.88, desc="Preparing line previews")
            overlay, gallery = _page_visuals(result)
            archived_page = replay_service.archive_page(Path(image_path))
            history_repository.record(
                run_type="whole_page",
                status="success",
                input_path=str(archived_page),
                model_paths=[str(model_path)],
                device=device,
                line_count=len(result.lines),
                prediction=result.transcription,
                elapsed_seconds=result.elapsed_seconds,
                details={
                    "segmentation_seconds": result.segmentation_seconds,
                    "recognition_seconds": result.recognition_seconds,
                    "lines": [
                        {
                            "index": line.index,
                            "line_id": line.line_id,
                            "prediction": line.prediction,
                            "confidence": line.mean_confidence,
                            "character_confidences": line.character_confidences,
                            "baseline": line.baseline,
                            "boundary": line.boundary,
                            "bbox": line.bbox,
                        }
                        for line in result.lines
                    ],
                },
            )
            progress(1.0, desc="Page recognition complete")
            return (
                overlay,
                result.transcription,
                _page_summary(result, device),
                _page_table(result),
                gallery,
            )
        except Exception as exc:
            history_repository.record(
                run_type="whole_page",
                status="failed",
                input_path=(
                    None
                    if selected_input is None
                    else str(Path(selected_input).resolve())
                ),
                model_paths=([] if selected_model is None else [str(selected_model)]),
                device=device,
                error=str(exc),
            )
            raise gr.Error(str(exc)) from exc

    def recognize_single(
        model_selection: str | None,
        custom_model_path: str,
        image_path: str | None,
        ground_truth: str,
        device: str,
        base_direction: str,
        normalization: str,
        case_sensitive: bool,
    ) -> tuple[str, str, pd.DataFrame]:
        selected_model = custom_model_path or model_selection
        try:
            if not image_path:
                raise ValueError("Upload a line or field crop first.")
            model_path = _selected_model(model_selection, custom_model_path)
            result = service.recognize(
                image_path=Path(image_path),
                model_path=model_path,
                device=device,
                base_direction=base_direction,
            )
            history_repository.record(
                run_type="single_crop",
                status="success",
                input_path=str(Path(image_path).resolve()),
                model_paths=[str(model_path)],
                device=device,
                line_count=1,
                prediction=result.prediction,
                elapsed_seconds=result.elapsed_seconds,
                details={
                    "ground_truth": ground_truth,
                    "mean_confidence": result.mean_confidence,
                    "metrics": (
                        None
                        if not ground_truth.strip()
                        else calculate_error_metrics(
                            ground_truth,
                            result.prediction,
                            normalization=normalization,
                            case_sensitive=case_sensitive,
                        ).__dict__
                    ),
                },
            )
            return (
                result.prediction,
                _metric_markdown(
                    result,
                    ground_truth,
                    normalization,
                    case_sensitive,
                    device,
                ),
                _confidence_table(result),
            )
        except Exception as exc:
            history_repository.record(
                run_type="single_crop",
                status="failed",
                input_path=(
                    None
                    if image_path is None
                    else str(Path(image_path).resolve())
                ),
                model_paths=([] if selected_model is None else [str(selected_model)]),
                device=device,
                error=str(exc),
            )
            raise gr.Error(str(exc)) from exc

    def compare_models(
        model_selections: list[str] | None,
        image_path: str | None,
        ground_truth: str,
        device: str,
        base_direction: str,
        normalization: str,
        case_sensitive: bool,
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[pd.DataFrame, str]:
        selected_input = image_path
        selected_models = model_selections or []
        try:
            if not image_path:
                raise ValueError("Upload a line or field crop first.")
            if not model_selections:
                raise ValueError("Select at least one model to compare.")
            rows: list[dict[str, object]] = []
            total_elapsed = 0.0
            total = len(model_selections)
            for index, selection in enumerate(model_selections):
                progress(index / total, desc=f"Loading model {index + 1}/{total}")
                model_path = resolve_existing_file(
                    selection, expected_suffix=".mlmodel"
                )
                result = service.recognize(
                    image_path=Path(image_path),
                    model_path=model_path,
                    device=device,
                    base_direction=base_direction,
                )
                total_elapsed += result.elapsed_seconds
                metrics = (
                    calculate_error_metrics(
                        ground_truth,
                        result.prediction,
                        normalization=normalization,
                        case_sensitive=case_sensitive,
                    )
                    if ground_truth.strip()
                    else None
                )
                rows.append(
                    {
                        "Model": model_path.name,
                        "Prediction": result.prediction,
                        "CER %": (
                            None if metrics is None else round(metrics.cer * 100, 3)
                        ),
                        "WER %": (
                            None if metrics is None else round(metrics.wer * 100, 3)
                        ),
                        "Confidence %": (
                            None
                            if result.mean_confidence is None
                            else round(result.mean_confidence * 100, 2)
                        ),
                        "Time (s)": round(result.elapsed_seconds, 3),
                    }
                )
            history_repository.record(
                run_type="compare_models",
                status="success",
                input_path=str(Path(image_path).resolve()),
                model_paths=[str(resolve_existing_file(selection, expected_suffix=".mlmodel")) for selection in model_selections],
                device=device,
                line_count=1,
                elapsed_seconds=total_elapsed,
                details={
                    "ground_truth": ground_truth,
                    "rows": rows,
                },
            )
            progress(1.0, desc="Comparison complete")
            return (
                pd.DataFrame(rows),
                f"Compared **{len(rows)}** model(s) on one crop.",
            )
        except Exception as exc:
            history_repository.record(
                run_type="compare_models",
                status="failed",
                input_path=(
                    None
                    if selected_input is None
                    else str(Path(selected_input).resolve())
                ),
                model_paths=[str(selection) for selection in selected_models],
                device=device,
                error=str(exc),
            )
            raise gr.Error(str(exc)) from exc

    def evaluate_batch(
        model_selection: str | None,
        custom_model_path: str,
        dataset_path: str,
        device: str,
        base_direction: str,
        normalization: str,
        case_sensitive: bool,
        limit: float,
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[str, pd.DataFrame, str | None]:
        selected_model = custom_model_path or model_selection
        selected_dataset = dataset_path
        try:
            model_path = _selected_model(model_selection, custom_model_path)
            dataset = resolve_existing_directory(dataset_path)

            def report_progress(completed: int, total: int) -> None:
                fraction = completed / total if total else 0
                progress(
                    fraction,
                    desc=f"Recognizing {completed}/{total} paired crops",
                )

            evaluation = service.evaluate_folder(
                dataset_path=dataset,
                model_path=model_path,
                device=device,
                normalization=normalization,
                case_sensitive=case_sensitive,
                limit=max(0, int(limit or 0)),
                base_direction=base_direction,
                progress_callback=report_progress,
            )
            elapsed = sum(
                row.recognition.elapsed_seconds for row in evaluation.rows
            )
            metrics = evaluation.aggregate_metrics
            history_repository.record(
                run_type="evaluate_folder",
                status="success",
                dataset_path=str(dataset),
                model_paths=[str(model_path)],
                device=device,
                line_count=len(evaluation.rows),
                elapsed_seconds=elapsed,
                report_path=(
                    None
                    if evaluation.report_path is None
                    else str(evaluation.report_path)
                ),
                details={
                    "missing_ground_truth": [
                        str(path) for path in evaluation.missing_ground_truth
                    ],
                    "aggregate_metrics": {
                        "character_count": metrics.character_count,
                        "character_errors": metrics.character_errors,
                        "cer": metrics.cer,
                        "word_count": metrics.word_count,
                        "word_errors": metrics.word_errors,
                        "wer": metrics.wer,
                    },
                    "rows": [
                        {
                            "image": str(row.image_path),
                            "prediction": row.recognition.prediction,
                            "ground_truth": row.ground_truth,
                            "cer": row.metrics.cer,
                            "wer": row.metrics.wer,
                        }
                        for row in evaluation.rows
                    ],
                },
            )
            summary = (
                f"### Evaluation complete\n\n"
                f"**Model:** `{evaluation.model_path.name}`  \n"
                f"**Paired crops:** {len(evaluation.rows)} · "
                f"**Missing `.gt.txt`:** {len(evaluation.missing_ground_truth)}  \n"
                f"**CER:** {metrics.cer * 100:.3f}% "
                f"({metrics.character_errors}/{metrics.character_count})  \n"
                f"**WER:** {metrics.wer * 100:.3f}% "
                f"({metrics.word_errors}/{metrics.word_count})  \n"
                f"**Recognition time:** {elapsed:.2f} s"
            )
            return (
                summary,
                _batch_table(evaluation),
                str(evaluation.report_path) if evaluation.report_path else None,
            )
        except Exception as exc:
            history_repository.record(
                run_type="evaluate_folder",
                status="failed",
                dataset_path=selected_dataset or None,
                model_paths=([] if selected_model is None else [str(selected_model)]),
                device=device,
                error=str(exc),
            )
            raise gr.Error(str(exc)) from exc

    def refresh_history() -> pd.DataFrame:
        """Return the newest local run records for the history tab."""
        return _history_table(history_repository)

    def reopen_history_run(
        run_id: float | None,
        fallback_image_path: str | None,
    ) -> tuple[
        str,
        Image.Image,
        str,
        pd.DataFrame,
        list[tuple[Image.Image, str]],
    ]:
        """Rebuild a whole-page run's visuals from saved local data."""
        try:
            if not run_id:
                raise ValueError("Enter a whole-page run ID first.")
            record = history_repository.get_run(int(run_id))
            if record is None:
                raise ValueError(f"Run {int(run_id)} was not found.")
            source_exists = bool(
                record.input_path and Path(record.input_path).is_file()
            )
            if not source_exists:
                if not fallback_image_path:
                    raise FileNotFoundError(
                        "The source page for this run is missing. Upload the "
                        "original page in the fallback field and reopen it again."
                    )
                archived_page = replay_service.archive_page(
                    Path(fallback_image_path)
                )
                history_repository.update_input_path(
                    record.id,
                    str(archived_page),
                )
                record = replace(record, input_path=str(archived_page))
            result = replay_service.reconstruct_page(record)
            overlay, gallery = _page_visuals(result)
            status = (
                f"### Reopened run {record.id}\n\n"
                f"Rebuilt **{len(result.lines)}** line crops from the archived "
                "page and saved coordinates. BLLA and HTR were not rerun."
            )
            return (
                status,
                overlay,
                result.transcription,
                _page_table(result),
                gallery,
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def select_history_run(
        table: pd.DataFrame,
        event: gr.SelectData,
    ) -> int | None:
        """Copy the run ID from the selected history row into the reopen control."""
        index = event.index
        row_index = index[0] if isinstance(index, (list, tuple)) else index
        if not isinstance(row_index, int) or table.empty:
            return None
        return int(table.iloc[row_index]["ID"])

    line_headers = ["Line", "Prediction", "Confidence %", "Crop box"]
    comparison_headers = [
        "Model",
        "Prediction",
        "CER %",
        "WER %",
        "Confidence %",
        "Time (s)",
    ]
    batch_headers = [
        "Image",
        "Ground truth",
        "Prediction",
        "CER %",
        "WER %",
        "Confidence %",
        "Time (s)",
    ]

    with gr.Blocks(title="HTR Model Tester") as app:
        gr.HTML(
            f"""
            <section class="app-hero">
              <div class="hero-copy">
                <div class="hero-eyebrow">Local Kraken workbench</div>
                <h1>HTR Model Tester</h1>
                <p>Segment complete pages, inspect recognized lines, compare
                checkpoints, and measure CER/WER against verified Italian text.</p>
              </div>
              <div class="hero-path">
                Model library
                <code>{html.escape(str(repository.root))}</code>
              </div>
            </section>
            """
        )
        with gr.Row(elem_classes="toolbar"):
            model_status = gr.Markdown(
                f"**{len(model_choices)} models ready** · "
                f"CUDA **{'available' if torch.cuda.is_available() else 'unavailable'}**",
                elem_classes="model-status",
            )
            refresh_button = gr.Button(
                "↻ Refresh models",
                size="sm",
                elem_classes="compact-button",
            )

        with gr.Tabs(elem_classes="workbench-tabs"):
            with gr.Tab("Whole page"):
                gr.HTML(
                    """
                    <div class="tab-intro">
                      <h2>Recognize a complete register page</h2>
                      <p>BLLA finds the handwritten lines; your selected HTR
                      checkpoint recognizes them in reading order.</p>
                    </div>
                    """
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, elem_classes="panel-card"):
                        gr.HTML('<div class="panel-title">1 · Source page</div>')
                        page_image = gr.Image(
                            label="Complete page image",
                            type="filepath",
                            sources=["upload", "clipboard"],
                            image_mode=None,
                            height=430,
                        )
                    with gr.Column(scale=4, elem_classes="panel-card"):
                        gr.HTML('<div class="panel-title">2 · Recognition setup</div>')
                        page_model = gr.Dropdown(
                            choices=model_choices,
                            value=default_model,
                            label="HTR model",
                            filterable=True,
                        )
                        page_device = gr.Radio(
                            choices=device_choices,
                            value=default_device,
                            label="Device",
                        )
                        page_direction = gr.Radio(
                            choices=[
                                ("Left-to-right", "L"),
                                ("Right-to-left", "R"),
                            ],
                            value="L",
                            label="Reading direction",
                        )
                        with gr.Accordion(
                            "Advanced · custom models",
                            open=False,
                            elem_classes="advanced-panel",
                        ):
                            custom_page_model = gr.Textbox(
                                label="Custom HTR model path",
                                placeholder=(
                                    r"D:\work\Infoscribe\HTR\Models\...\model.mlmodel"
                                ),
                            )
                            custom_segmentation_model = gr.Textbox(
                                label="Custom BLLA model path",
                                placeholder=(
                                    "Leave empty to use Kraken's bundled blla.mlmodel"
                                ),
                                info="Only override this when testing another segmenter.",
                            )
                        page_run = gr.Button(
                            "Segment and recognize page",
                            variant="primary",
                            size="lg",
                            elem_classes="action-button",
                        )

                page_summary = gr.Markdown(
                    "Upload a page, choose a checkpoint, then run recognition.",
                    elem_classes="metric-card",
                )
                with gr.Row(equal_height=False):
                    page_overlay = gr.Image(
                        label="Line geometry and reading order",
                        interactive=False,
                        height=610,
                        scale=5,
                    )
                    page_transcription = gr.Textbox(
                        label="Full transcription",
                        lines=22,
                        buttons=["copy"],
                        scale=4,
                    )
                with gr.Tabs(elem_classes="results-tabs"):
                    with gr.Tab("Line crops"):
                        page_gallery = gr.Gallery(
                            label="Detected lines",
                            columns=2,
                            object_fit="contain",
                            height=560,
                        )
                    with gr.Tab("Line table"):
                        page_lines_table = gr.Dataframe(
                            value=pd.DataFrame(columns=line_headers),
                            headers=line_headers,
                            datatype=["number", "str", "number", "str"],
                            interactive=False,
                            label="Lines in reading order",
                            wrap=True,
                            max_height=520,
                            buttons=["copy", "fullscreen"],
                            show_search="search",
                            elem_classes="dataframe-wrap",
                        )
                page_run.click(
                    fn=recognize_whole_page,
                    inputs=[
                        page_model,
                        custom_page_model,
                        page_image,
                        page_device,
                        page_direction,
                        custom_segmentation_model,
                    ],
                    outputs=[
                        page_overlay,
                        page_transcription,
                        page_summary,
                        page_lines_table,
                        page_gallery,
                    ],
                    concurrency_limit=1,
                )

            build_page_ground_truth_tab(project_root)

            with gr.Tab("Single crop"):
                gr.HTML(
                    """
                    <div class="tab-intro">
                      <h2>Test one line or field</h2>
                      <p>Fast checkpoint inspection. Add verified text only when
                      you want CER and WER for this crop.</p>
                    </div>
                    """
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, elem_classes="panel-card"):
                        gr.HTML('<div class="panel-title">1 · Crop and reference</div>')
                        single_image = gr.Image(
                            label="Line or field crop",
                            type="filepath",
                            sources=["upload", "clipboard"],
                            image_mode=None,
                            height=300,
                        )
                        single_truth = gr.Textbox(
                            label="Verified ground truth · optional",
                            lines=2,
                            placeholder="Exact transcription for CER/WER",
                        )
                    with gr.Column(scale=4, elem_classes="panel-card"):
                        gr.HTML('<div class="panel-title">2 · Recognition setup</div>')
                        single_model = gr.Dropdown(
                            choices=model_choices,
                            value=default_model,
                            label="HTR model",
                            filterable=True,
                        )
                        single_device = gr.Radio(
                            choices=device_choices,
                            value=default_device,
                            label="Device",
                        )
                        with gr.Accordion(
                            "Advanced · path and metric rules",
                            open=False,
                            elem_classes="advanced-panel",
                        ):
                            custom_single_model = gr.Textbox(
                                label="Custom model path",
                                placeholder=(
                                    r"D:\work\Infoscribe\HTR\Models\...\model.mlmodel"
                                ),
                            )
                            single_direction = gr.Radio(
                                choices=[
                                    ("Auto", "auto"),
                                    ("Left-to-right", "L"),
                                    ("Right-to-left", "R"),
                                ],
                                value="auto",
                                label="Base direction",
                            )
                            single_normalization = gr.Dropdown(
                                choices=list(NORMALIZATION_FORMS),
                                value="NFD",
                                label="Metric normalization",
                            )
                            single_case = gr.Checkbox(
                                value=True,
                                label="Case-sensitive metrics",
                            )
                        single_run = gr.Button(
                            "Recognize crop",
                            variant="primary",
                            size="lg",
                            elem_classes="action-button",
                        )
                with gr.Row(equal_height=False):
                    single_prediction = gr.Textbox(
                        label="Prediction",
                        lines=5,
                        buttons=["copy"],
                        scale=5,
                    )
                    single_metrics = gr.Markdown(
                        "Results and metrics will appear here.",
                        elem_classes="metric-card",
                        scale=4,
                    )
                with gr.Accordion(
                    "Character confidence details",
                    open=False,
                    elem_classes="advanced-panel",
                ):
                    single_confidences = gr.Dataframe(
                        value=pd.DataFrame(
                            columns=["Index", "Character", "Confidence %"]
                        ),
                        headers=["Index", "Character", "Confidence %"],
                        datatype=["number", "str", "number"],
                        interactive=False,
                        label="Per-character confidence",
                        max_height=320,
                        buttons=["copy"],
                        elem_classes="dataframe-wrap",
                    )
                single_run.click(
                    fn=recognize_single,
                    inputs=[
                        single_model,
                        custom_single_model,
                        single_image,
                        single_truth,
                        single_device,
                        single_direction,
                        single_normalization,
                        single_case,
                    ],
                    outputs=[
                        single_prediction,
                        single_metrics,
                        single_confidences,
                    ],
                    concurrency_limit=1,
                )

            with gr.Tab("Compare models"):
                gr.HTML(
                    """
                    <div class="tab-intro">
                      <h2>Compare checkpoints on the same crop</h2>
                      <p>Select two or more models to compare predictions,
                      confidence, speed, and optional CER/WER side by side.</p>
                    </div>
                    """
                )
                with gr.Column(elem_classes="panel-card"):
                    compare_models_dropdown = gr.Dropdown(
                        choices=model_choices,
                        value=[default_model] if default_model else [],
                        multiselect=True,
                        label="Models to compare",
                        filterable=True,
                    )
                    with gr.Row(equal_height=False):
                        compare_image = gr.Image(
                            label="Line or field crop",
                            type="filepath",
                            sources=["upload", "clipboard"],
                            image_mode=None,
                            height=280,
                            scale=5,
                        )
                        with gr.Column(scale=4):
                            compare_truth = gr.Textbox(
                                label="Verified ground truth · optional",
                                lines=3,
                                placeholder="Exact transcription for CER/WER",
                            )
                            compare_device = gr.Radio(
                                choices=device_choices,
                                value=default_device,
                                label="Device",
                            )
                            with gr.Accordion(
                                "Advanced · metric rules",
                                open=False,
                                elem_classes="advanced-panel",
                            ):
                                compare_direction = gr.Radio(
                                    choices=[
                                        ("Auto", "auto"),
                                        ("Left-to-right", "L"),
                                        ("Right-to-left", "R"),
                                    ],
                                    value="auto",
                                    label="Base direction",
                                )
                                compare_normalization = gr.Dropdown(
                                    choices=list(NORMALIZATION_FORMS),
                                    value="NFD",
                                    label="Normalization",
                                )
                                compare_case = gr.Checkbox(
                                    value=True,
                                    label="Case-sensitive",
                                )
                            compare_run = gr.Button(
                                "Compare selected models",
                                variant="primary",
                                size="lg",
                                elem_classes="action-button",
                            )
                compare_status = gr.Markdown(
                    "Comparison summary will appear here.",
                    elem_classes="status-card",
                )
                compare_table = gr.Dataframe(
                    value=pd.DataFrame(columns=comparison_headers),
                    headers=comparison_headers,
                    datatype=[
                        "str",
                        "str",
                        "number",
                        "number",
                        "number",
                        "number",
                    ],
                    interactive=False,
                    label="Checkpoint comparison",
                    wrap=True,
                    max_height=520,
                    buttons=["copy", "fullscreen"],
                    elem_classes="dataframe-wrap",
                )
                compare_run.click(
                    fn=compare_models,
                    inputs=[
                        compare_models_dropdown,
                        compare_image,
                        compare_truth,
                        compare_device,
                        compare_direction,
                        compare_normalization,
                        compare_case,
                    ],
                    outputs=[compare_table, compare_status],
                    concurrency_limit=1,
                )

            with gr.Tab("Evaluate folder"):
                gr.HTML(
                    """
                    <div class="tab-intro">
                      <h2>Evaluate a verified crop dataset</h2>
                      <p>Pair each image with a sibling <code>.gt.txt</code>
                      file. Nested folders are supported; unpaired images are skipped.</p>
                    </div>
                    """
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, elem_classes="panel-card"):
                        gr.HTML('<div class="panel-title">1 · Dataset</div>')
                        batch_dataset = gr.Textbox(
                            label="Verified dataset folder",
                            placeholder=(
                                r"D:\work\Infoscribe\HTR\verified_test"
                            ),
                            info=(
                                "Windows D:\\... and WSL /mnt/d/... paths are accepted."
                            ),
                        )
                        batch_model = gr.Dropdown(
                            choices=model_choices,
                            value=default_model,
                            label="HTR model",
                            filterable=True,
                        )
                    with gr.Column(scale=4, elem_classes="panel-card"):
                        gr.HTML('<div class="panel-title">2 · Evaluation setup</div>')
                        batch_device = gr.Radio(
                            choices=device_choices,
                            value=default_device,
                            label="Device",
                        )
                        batch_limit = gr.Number(
                            value=0,
                            minimum=0,
                            precision=0,
                            label="Maximum paired crops",
                            info="0 evaluates the complete folder.",
                        )
                        with gr.Accordion(
                            "Advanced · path and metric rules",
                            open=False,
                            elem_classes="advanced-panel",
                        ):
                            custom_batch_model = gr.Textbox(
                                label="Custom model path",
                                placeholder=(
                                    r"D:\work\Infoscribe\HTR\Models\...\model.mlmodel"
                                ),
                            )
                            batch_direction = gr.Radio(
                                choices=[
                                    ("Auto", "auto"),
                                    ("Left-to-right", "L"),
                                    ("Right-to-left", "R"),
                                ],
                                value="auto",
                                label="Base direction",
                            )
                            batch_normalization = gr.Dropdown(
                                choices=list(NORMALIZATION_FORMS),
                                value="NFD",
                                label="Metric normalization",
                            )
                            batch_case = gr.Checkbox(
                                value=True,
                                label="Case-sensitive metrics",
                            )
                        batch_run = gr.Button(
                            "Evaluate folder",
                            variant="primary",
                            size="lg",
                            elem_classes="action-button",
                        )
                batch_summary = gr.Markdown(
                    "Choose a folder containing verified image/text pairs.",
                    elem_classes="metric-card",
                )
                batch_table = gr.Dataframe(
                    value=pd.DataFrame(columns=batch_headers),
                    headers=batch_headers,
                    datatype=[
                        "str",
                        "str",
                        "str",
                        "number",
                        "number",
                        "number",
                        "number",
                    ],
                    interactive=False,
                    label="Per-image results",
                    wrap=True,
                    max_height=600,
                    buttons=["copy", "fullscreen"],
                    show_search="search",
                    elem_classes="dataframe-wrap",
                )
                batch_report = gr.File(label="CSV report")
                batch_run.click(
                    fn=evaluate_batch,
                    inputs=[
                        batch_model,
                        custom_batch_model,
                        batch_dataset,
                        batch_device,
                        batch_direction,
                        batch_normalization,
                        batch_case,
                        batch_limit,
                    ],
                    outputs=[batch_summary, batch_table, batch_report],
                    concurrency_limit=1,
                )

            with gr.Tab("Run history"):
                gr.HTML(
                    f"""
                    <div class="tab-intro">
                      <h2>Reopen a saved whole-page result</h2>
                      <p>Every attempt is stored locally in
                      <code>{html.escape(str(history_repository.database_path))}</code>.
                      Click a row to fill its Run ID, then reopen it.</p>
                    </div>
                    """
                )
                with gr.Row(elem_classes="panel-card"):
                    history_refresh = gr.Button(
                        "↻ Refresh history",
                        variant="secondary",
                        size="sm",
                    )
                    history_run_id = gr.Number(
                        value=None,
                        label="Selected Run ID",
                        minimum=1,
                        precision=0,
                        scale=1,
                    )
                    history_reopen = gr.Button(
                        "Reopen whole-page run",
                        variant="primary",
                        elem_classes="action-button",
                    )
                history_table = gr.Dataframe(
                    value=_history_table(history_repository),
                    interactive=False,
                    label="Saved runs · newest first",
                    wrap=True,
                    max_height=500,
                    buttons=["copy", "fullscreen"],
                    show_search="search",
                    elem_classes=["dataframe-wrap", "history-table"],
                )
                with gr.Accordion(
                    "Source page missing? Attach the original",
                    open=False,
                    elem_classes="advanced-panel",
                ):
                    gr.Markdown(
                        "Only needed for older runs whose source image was moved. "
                        "After upload, the page is archived and the run reopens automatically."
                    )
                    history_fallback_page = gr.Image(
                        label="Original page",
                        type="filepath",
                        sources=["upload", "clipboard"],
                        image_mode=None,
                        height=220,
                    )
                history_reopen_status = gr.Markdown(
                    "Select a successful Whole page row, then choose **Reopen**.",
                    elem_classes="metric-card",
                )
                with gr.Row(equal_height=False):
                    history_overlay = gr.Image(
                        label="Saved line geometry",
                        interactive=False,
                        height=610,
                        scale=5,
                    )
                    history_transcription = gr.Textbox(
                        label="Saved transcription",
                        lines=22,
                        buttons=["copy"],
                        scale=4,
                    )
                with gr.Tabs(elem_classes="results-tabs"):
                    with gr.Tab("Regenerated crops"):
                        history_gallery = gr.Gallery(
                            label="Line crops rebuilt from saved coordinates",
                            columns=2,
                            object_fit="contain",
                            height=560,
                        )
                    with gr.Tab("Saved line table"):
                        history_lines_table = gr.Dataframe(
                            value=pd.DataFrame(columns=line_headers),
                            headers=line_headers,
                            datatype=["number", "str", "number", "str"],
                            interactive=False,
                            label="Lines in reading order",
                            wrap=True,
                            max_height=520,
                            buttons=["copy", "fullscreen"],
                            show_search="search",
                            elem_classes="dataframe-wrap",
                        )
                history_refresh.click(
                    fn=refresh_history,
                    outputs=history_table,
                    concurrency_limit=1,
                )
                history_table.select(
                    fn=select_history_run,
                    inputs=history_table,
                    outputs=history_run_id,
                    concurrency_limit=1,
                )
                history_reopen_outputs = [
                    history_reopen_status,
                    history_overlay,
                    history_transcription,
                    history_lines_table,
                    history_gallery,
                ]
                history_reopen.click(
                    fn=reopen_history_run,
                    inputs=[history_run_id, history_fallback_page],
                    outputs=history_reopen_outputs,
                    concurrency_limit=1,
                )
                history_run_id.submit(
                    fn=reopen_history_run,
                    inputs=[history_run_id, history_fallback_page],
                    outputs=history_reopen_outputs,
                    concurrency_limit=1,
                )
                history_fallback_page.upload(
                    fn=reopen_history_run,
                    inputs=[history_run_id, history_fallback_page],
                    outputs=history_reopen_outputs,
                    concurrency_limit=1,
                )

        with gr.Accordion(
            "Help · scope and metric policy",
            open=False,
            elem_classes="advanced-panel",
        ):
            gr.Markdown(
                "- **Whole page** uses Kraken BLLA segmentation followed by HTR; "
                "it does not infer civil-register fields or records.\n"
                "- **PAGE Ground Truth** preserves imported Transkribus geometry; "
                "only operator-verified text is exported for training.\n"
                "- A Gemma cloud draft sends the selected region and line crops "
                "to the configured Ollama endpoint.\n"
                "- Keep a final verified test set separate from all training data.\n"
                "- NFD is the default metric normalization used by this Italian "
                "McCATMuS workflow.\n"
                "- The UI and Kraken inference stay local on `127.0.0.1`; "
                "Ollama cloud use is explicit and manual."
            )

        refresh_button.click(
            fn=refresh_models,
            outputs=[
                page_model,
                single_model,
                compare_models_dropdown,
                batch_model,
                model_status,
            ],
            concurrency_limit=1,
        )

    return cast(gr.Blocks, app)
