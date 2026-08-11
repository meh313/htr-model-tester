# HTR Model Tester

A local Gradio application for testing Kraken recognition models on complete
handwritten pages or individual line/field crops. It runs inside the existing
Ubuntu WSL environment and searches recursively for `.mlmodel` files below
`D:\work\Infoscribe\HTR\Models`.

## Features

- Segment a complete page with Kraken's bundled BLLA model.
- Recognize every detected line, in reading order, with the selected HTR model.
- Show a numbered polygon overlay, individual line previews, confidence, and
  the complete page transcription.
- Recognize one uploaded or clipboard-pasted line/field crop.
- Show the prediction, mean confidence, per-character confidence, and runtime.
- Calculate CER and WER when verified ground truth is supplied.
- Compare several checkpoints on the same crop.
- Evaluate a complete folder with paired images and `.gt.txt` transcriptions.
- Export a UTF-8 CSV report containing per-image and aggregate metrics.
- Persist every successful or failed run in a local `htr_runs.db3` database.
- Browse run history and restore saved page results directly in the UI.
- Import Transkribus PAGE XML without rerunning layout analysis.
- Preserve page, act, region, baseline, and line order while reviewing.
- Generate editable vision-model drafts through Ollama or OpenRouter.
- Persist human verification separately from Transkribus and AI drafts.
- Export only verified lines as corrected PAGE XML and Kraken-ready page-safe
  train/validation/test splits.
- Use the RTX GPU or CPU.
- Keep a two-model cache to avoid repeatedly loading checkpoints while limiting
  GPU memory use.

The application UI is local-only at `127.0.0.1`. Kraken recognition remains
local. The optional **PAGE Ground Truth** tab sends the selected region and line
crops to the explicitly selected Ollama or OpenRouter provider only when a
generation button is clicked. Cloud providers process those images remotely.
An OpenRouter key entered in the password field is used only for the request and
is not stored by this app.

Run history is stored at `htr_runs.db3` beside `app.py`. The database stores
paths, model names, predictions, metrics, timing, and errors; it does not copy
the uploaded images or model binaries.

Successful whole-page runs archive one source-page copy under `run_assets/`.
In **Run history**, click a row to fill its Run ID, then click
**Reopen whole-page run** to
rebuild the saved polygon overlay, line crops, line table, and transcription
without rerunning BLLA or HTR. The database itself still contains no images.
For an older run whose temporary source page has disappeared, upload that same
page in **Original page fallback** once; uploading it automatically archives,
relinks, and restores the run.

## Whole-page recognition

Open the **Whole page** tab, select an HTR checkpoint, upload the register page,
and click **Segment and recognize page**. Italian pages should keep the default
**Left-to-right** reading direction.

Kraken's bundled `blla.mlmodel` is selected automatically. A different BLLA
`.mlmodel` can be supplied in the optional custom segmentation path. The crop
gallery displays rectangular previews for convenience, but HTR recognition
uses each complete polygon detected by BLLA.

## Start

From PowerShell:

```powershell
Set-Location 'D:\work\Infoscribe\HTR\HTR Model Tester'
.\Start-HTRModelTester.ps1
```

Then open <http://127.0.0.1:7860>. Press `Ctrl+C` in PowerShell to stop it.

Use a different port if necessary:

```powershell
.\Start-HTRModelTester.ps1 -Port 7861
```

## Folder evaluation format

Each image must have a sibling ground-truth text file with the same stem:

```text
verified_test/
├── line_001.jpg
├── line_001.gt.txt
├── line_002.png
└── line_002.gt.txt
```

The app accepts either a Windows path such as
`D:\work\Infoscribe\HTR\Italian\verified_test` or the corresponding WSL path.
Subfolders are scanned recursively. Images without `.gt.txt` are skipped and
counted in the result.

CSV reports are written to `results/`. They are encoded as UTF-8 with BOM so
Italian and French characters display correctly in Excel.

## PAGE Ground Truth

Provide a folder containing paired page images and PAGE XML files. The importer
reuses Transkribus regions, reading order, line polygons, and baselines.
Non-paragraph regions suggest a new death-act group; following paragraph
regions inherit that group until the next anchor. Leading paragraphs are marked
as continuations. Every suggested Act ID remains editable.

Exact-line crops use the unpadded bounding box of the Transkribus TextLine
polygon. When a TextLine polygon is missing, the imported line geometry already
falls back to its Baseline coordinates. TextRegion geometry is used only for the
separate context crop.

The review workflow keeps the original Transkribus draft, model suggestion,
and operator-verified transcription separate. Only the final value marked
**Verified** is eligible for export. Source JPG and XML files are never
overwritten.

You can generate one selected line or process every line on the current page
sequentially. Page generation saves each successful draft immediately and can
skip existing drafts for safe resumption. **Accept / verify & next** uses the
operator text when entered, otherwise it accepts the model suggestion directly.
**Accept all model drafts on this page** verifies every available page draft at
once while preserving lines that were already verified.

Exports are written below `results/page_ground_truth_exports/` and include
corrected PAGE XML copies, PNG/`.gt.txt` line pairs, provenance metadata, act
grouping, and complete-page splits. Keep first-page exclusion enabled when the
first image is a cover.

The default Ollama configuration is `http://localhost:11434` with model
`gemma4:31b-cloud`. Refresh its dropdown to read models from Ollama. Select
OpenRouter and load its searchable catalog to choose among current models that
accept images and return text. Paste an API key into the password field or set
`OPENROUTER_API_KEY` in the WSL environment; the key is never persisted.

## Important scope

Whole-page mode detects text lines, not civil-register fields, columns, records,
or semantic structure. Complicated tables may therefore need a BLLA model
fine-tuned for the target register layout. Keep final test pages and crops
completely separate from later training data.

## Environment

The tested environment is:

- Ubuntu WSL 2
- Python 3.12
- Kraken 6.0.0
- Gradio 6.20.0
- PyTorch 2.7.1 with CUDA
- `rich==13.9.4` retained for Kraken 6 compatibility

To restore the Python dependencies:

```powershell
wsl.exe -d Ubuntu -- /home/mehdi/.local/bin/uv pip install `
  --python /home/mehdi/.venvs/kraken-italian-v6/bin/python `
  -r '/mnt/d/work/Infoscribe/HTR/HTR Model Tester/requirements.txt'
```
