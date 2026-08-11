# tests

## Purpose

Pytest suite for path conversion, recognition helpers, PAGE XML ground truth,
vision service adapters, and UI input normalization.

## Ownership

- Path/folder picker: `test_path_service.py`
- PAGE XML workflow: `test_pagexml_ground_truth.py`
- UI helpers: `test_ui.py`

## Local Contracts

- Tests run in the WSL Kraken venv used by `Start-HTRModelTester.ps1`
- Do not require a live Gradio server for unit tests
- Folder-picker tests mock `subprocess.run` / `shutil.which`; they must not open
  a real Windows dialog

## Work Guidance

- Prefer focused unit tests beside the changed helper
- Keep filesystem fixtures under pytest `tmp_path`

## Verification

- `python -m pytest -q` from the project root in the Kraken venv

## Child DOX Index

- None
