# htr_tester package

## Purpose

Python package that builds the Gradio UI and performs recognition, PAGE XML
review, vision drafting, export, and path conversion for the WSL-hosted app.

## Ownership

- Main UI tabs: `ui.py`
- PAGE Ground Truth tab: `page_ground_truth_ui.py`
- PAGE XML load/render: `pagexml_service.py`, `pagexml_domain.py`
- Review persistence: `ground_truth_repository.py`
- Vision providers: `ollama_service.py`, `openrouter_service.py`,
  `vision_transcription_service.py`
- Windows/WSL paths and folder picker: `path_service.py`
- Kraken recognition and folder eval: `recognition_service.py`

## Local Contracts

- PAGE Ground Truth loads a folder of paired JPG/PAGE XML files without rewriting
  Transkribus sources
- Dataset identity for review rows is the resolved project root path
- `pick_windows_directory()` opens a modern Explorer-style folder dialog via
  `powershell.exe` (WinForms `OpenFileDialog` + `FOS_PICKFOLDERS` reflection)
  and returns a Windows path string (or `None` if cancelled)
- `resolve_existing_directory()` accepts Windows or WSL paths

## Work Guidance

- Prefer native Windows folder browse over Gradio directory upload so large page
  images stay on disk and review keys remain stable
- Keep paste-into-textbox as a fallback next to Browse

## Verification

- Package tests live under `../tests`
- Path/folder-picker tests: `tests/test_path_service.py`

## Child DOX Index

- None
