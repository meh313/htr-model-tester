"""Local entry point for the HTR Model Tester Gradio application."""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr

from htr_tester.ui import APP_CSS, build_app


def main() -> None:
    """Build and launch the local-only Gradio application."""
    port = int(os.environ.get("HTR_TESTER_PORT", "7860"))
    model_root = Path(
        os.environ.get("HTR_MODEL_ROOT", "/mnt/d/work/Infoscribe/HTR/Models")
    ).expanduser()
    app = build_app(model_root=model_root)
    app.queue(default_concurrency_limit=1)
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        inbrowser=False,
        show_error=True,
        max_file_size="250mb",
        theme=gr.themes.Base(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
            spacing_size="sm",
            radius_size="md",
        ),
        css=APP_CSS,
        allowed_paths=[str(model_root), str(Path(__file__).parent / "results")],
        footer_links=[],
    )


if __name__ == "__main__":
    main()
