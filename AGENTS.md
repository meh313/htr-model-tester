# HTR Model Tester

## Purpose

Local Gradio app for testing Kraken HTR models and preparing verified PAGE XML
ground truth. Runs in Ubuntu WSL; the UI is opened from Windows at
`http://127.0.0.1`.

## Ownership

- Entry: `app.py`, `Start-HTRModelTester.ps1`
- Application package: `htr_tester/`
- Tests: `tests/`
- Operator docs: `README.md`

## Local Contracts

- Do not run `npm install`, package installs, or app builds unless the user asks
- Prefer absolute Windows paths in operator-facing text; convert via
  `htr_tester/path_service.py` for WSL filesystem access
- Keep the app local-only (`127.0.0.1`, `share=False`)
- Persist review/run state in `htr_runs.db3` beside `app.py`
- Keep `htr_runs.db3`, `run_assets/`, and `results/` local-only (gitignored)
- Vision/cloud calls happen only when the operator explicitly triggers them

## Work Guidance

- Read this file and every child `AGENTS.md` on the edit path before changing code
- Match existing Gradio dark panel patterns in `htr_tester/ui.py` and
  `htr_tester/page_ground_truth_ui.py`
- Folder picking uses the modern Windows Explorer dialog via `powershell.exe`
  (WinForms Vista folder picker), not the legacy tree-only Browse For Folder
  dialog

## Verification

- Existing check: `python -m pytest` inside the Kraken WSL venv
- Path helpers: `python -m pytest tests/test_path_service.py -q`

## Child DOX Index

- `htr_tester/AGENTS.md` — Gradio UI, recognition, PAGE XML, and path services
- `tests/AGENTS.md` — pytest coverage for package behavior
