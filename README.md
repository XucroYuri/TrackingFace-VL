# TrackingFace-VL

Local-first Eagle image analysis and organization pipeline for:

- detecting corner watermarks and producing crop bounds
- analyzing people / face visibility / occlusion / coarse age / gender presentation
- writing Eagle tags and annotation based on the analysis result
- optionally cropping the original asset after review

## Runtime Strategy

`trackingface-vl` now prefers a direct local GPU VLM path instead of routing everything through Ollama:

- face analysis: `InsightFace` on `onnxruntime-directml` on Windows
- multimodal description: `SmolVLM2-2.2B-Instruct` on CUDA via `torch + transformers`
- Ollama: kept as a fallback backend, but not the preferred path on this machine because Ollama is currently discovering CPU only

The default VLM backend is `auto`, which resolves to:

- `transformers` when CUDA is available
- `ollama` otherwise

## Requirements

- Windows + Python `3.12`
- Eagle running locally with the Eagle Skill / MCP tool server enabled on `http://127.0.0.1:41596`
- NVIDIA GPU for the preferred VLM path
- Ollama is optional unless you explicitly choose `--vlm-backend ollama`

## Install

1. Create and activate a virtual environment.
2. Install CUDA-enabled PyTorch first.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

3. Install the project.

```powershell
.\.venv\Scripts\python.exe -m pip install -e .[dev]
```

Optional: store reusable defaults in a JSON config file and pass it with `--config-path` to `doctor`, `analyze`, `apply`, or `process-tree`.

```json
{
  "vlm_backend": "transformers",
  "transformers_model": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
  "runtime_root": "runtime"
}
```

Notes:

- On Windows, `python-certifi-win32` is installed to let `huggingface_hub` use the system certificate store.
- The default Hugging Face endpoint is `https://hf-mirror.com`, which works better in the current network environment.
- The first `transformers` run downloads `HuggingFaceTB/SmolVLM2-2.2B-Instruct` into the local Hugging Face cache. Later runs reuse the cached model.

## Doctor

```powershell
.\.venv\Scripts\trackingface-vl.exe doctor
```

Structured output for automation:

```powershell
.\.venv\Scripts\trackingface-vl.exe doctor --json
```

`doctor --json` now emits a versioned health artifact with its own `schema_version`, `run_id`, and `generated_at` so it can be archived or compared across machines and runs.

This verifies:

- Eagle tool server connectivity
- Ollama availability
- InsightFace install state
- ONNX Runtime providers
- the selected VLM backend and GPU visibility

## Analyze

Analyze a subset of the Eagle library and write a manifest:

```powershell
.\.venv\Scripts\trackingface-vl.exe analyze --output-root runtime\runs\session-001 --limit 50
```

Analyze a specific Eagle folder:

```powershell
.\.venv\Scripts\trackingface-vl.exe analyze --output-root runtime\runs\folder-a --folder-id <EAGLE_FOLDER_ID>
```

If you omit `--limit`, `analyze` now paginates through the full folder or library instead of silently capping the run at 100 items.

Useful options:

- `--vlm-backend transformers|ollama|auto`
- `--transformers-model <repo-or-local-path>`
- `--transformers-endpoint <mirror-url>`
- `--ollama-model <model-name>`

Output:

- `results.jsonl`
- `latest.json`

The run manifest now includes:

- `schema_version`
- `run_id`
- `generated_at`
- runtime backend metadata under `config.runtime`
- summary-level `cache_hits` and `cache_misses`
- per-item `decision_reason`, `decision_explanation`, and `warnings`

Build a review queue from an existing manifest:

```powershell
.\.venv\Scripts\trackingface-vl.exe review-queue --manifest-path runtime\runs\session-001\latest.json
```

`review-queue.json` is now emitted as its own versioned artifact with artifact metadata plus provenance back to the source manifest.

Build an audit summary from an existing manifest:

```powershell
.\.venv\Scripts\trackingface-vl.exe eval --manifest-path runtime\runs\session-001\latest.json
```

`eval-report.json` and `run-diff.json` are also versioned artifacts with their own `run_id` / `generated_at`, while preserving provenance to the source manifest or baseline/candidate runs.

Compare two manifests from different runs:

```powershell
.\.venv\Scripts\trackingface-vl.exe compare-runs --baseline-path runtime\runs\session-001\latest.json --candidate-path runtime\runs\session-002\latest.json
```

The generated `run-diff.json` now carries source-run provenance (`baseline_run_id`, `baseline_generated_at`, `candidate_run_id`, `candidate_generated_at`) in addition to the item-level diffs.

Replay an existing manifest through the current decision engine without touching Eagle:

```powershell
.\.venv\Scripts\trackingface-vl.exe replay-manifest --manifest-path runtime\runs\session-001\latest.json
```

When rerunning `analyze` into an existing output directory, the tool now reuses cached item results whose `source_fingerprint` still matches the current asset on disk.
Those cache hits and misses are surfaced in `latest.json -> summary`.

## Apply

Write tags / annotation / folder routing back into Eagle:

```powershell
.\.venv\Scripts\trackingface-vl.exe apply --manifest-path runtime\runs\session-001\latest.json
```

Important:

- watermark cropping is disabled by default during `apply`
- enable destructive pixel mutation only when you are ready:

```powershell
.\.venv\Scripts\trackingface-vl.exe apply --manifest-path runtime\runs\session-001\latest.json --crop-assets
```

## Process Tree

Run the resumable tree processor against an Eagle folder tree:

```powershell
.\.venv\Scripts\trackingface-vl.exe process-tree --root-folder-id <EAGLE_FOLDER_ID> --output-root runtime\runs\tree-session --crop-assets
```

Useful options:

- `--folder-id <EAGLE_FOLDER_ID>` to restrict the run to one or more known folders
- `--limit-folders <N>` to cap discovery for a validation batch
- `--allow-warnings` to let the apply stage proceed on warning-bearing manifests instead of failing the folder closed
- `--cooldown-seconds <SECONDS>` to pause between folders and reduce sustained CPU / VRAM pressure
- `--release-resources` to run `gc.collect()` and best-effort CUDA cache cleanup after each folder

Recommended low-pressure launch on this machine:

```powershell
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
$env:NUMEXPR_NUM_THREADS='4'
$env:TOKENIZERS_PARALLELISM='false'
.\.venv\Scripts\trackingface-vl.exe process-tree --root-folder-id <EAGLE_FOLDER_ID> --output-root runtime\runs\tree-session --crop-assets --cooldown-seconds 3
```

Runtime output:

- `state.json` with `pending/running/completed/failed` folder status for resume support
- `folders/<folder-id>/latest.json` per processed Eagle folder
- CLI summary includes `items`, `cache_hits`, and `cache_misses` for the processed batch
- destructive cropping applies in place to the original asset when `--crop-assets` is enabled

## Incident Recovery

Generate a read-only incident report from an existing tree run:

```powershell
.\.venv\Scripts\trackingface-vl.exe incident-report --run-root runtime\runs\character-reference-full-safe --state-path runtime\runs\character-reference-full-safe\state.json
```

This writes `incident-report.json` under the run root and identifies destructive top-edge crop incidents without touching Eagle assets.
The incident report is now a versioned artifact with its own `schema_version`, `run_id`, `generated_at`, and manifest provenance.

Generate a recovery queue from the report:

```powershell
.\.venv\Scripts\trackingface-vl.exe recovery-queue --incident-report-path runtime\runs\character-reference-full-safe\incident-report.json --state-path runtime\runs\character-reference-full-safe\state.json --rewrite-state
```

Important:

- `recovery-queue` is read-only unless `--rewrite-state` is enabled
- `--rewrite-state` updates only the run `state.json`; it does not modify Eagle items or image pixels
- before rewriting, the current `state.json` is backed up as `state.pre-recovery-<timestamp>.json`
- `recovery-queue.json`, `recovery-cases.json`, and `network-recovery-map.json` are versioned artifacts with their own `run_id` plus upstream provenance when available
- rewritten state uses:
  - `affected_completed` for already-processed folders that require asset recovery
  - `pending_safe` for folders that have not been processed yet and can be resumed safely
  - `completed_safe` for completed folders without detected crop incidents

After you restore damaged assets, reopen affected folders for reanalysis:

```powershell
.\.venv\Scripts\trackingface-vl.exe reopen-recovery --state-path runtime\runs\character-reference-full-safe\state.json --all-affected
```

Important:

- `reopen-recovery` rewrites `affected_completed` folders back to `pending_safe`
- the command creates a `state.pre-reopen-<timestamp>.json` backup before modifying `state.json`
- use `--folder-id <EAGLE_FOLDER_ID>` to reopen only specific restored folders instead of all affected folders
- the command also writes a versioned `reopen-recovery.json` audit artifact by default

Index candidate source directories for original assets:

```powershell
.\.venv\Scripts\trackingface-vl.exe source-index --source-root E:\Downloads --source-root F:\Backup --output-path runtime\runs\character-reference-full-safe\source-index.json
```

Build a recovery mapping from the incident report to source candidates:

```powershell
.\.venv\Scripts\trackingface-vl.exe recovery-map --incident-report-path runtime\runs\character-reference-full-safe\incident-report.json --source-index-path runtime\runs\character-reference-full-safe\source-index.json --output-path runtime\runs\character-reference-full-safe\recovery-map.json
```

Merge local and network recovery outputs into one case list:

```powershell
.\.venv\Scripts\trackingface-vl.exe recovery-cases --recovery-map-path runtime\runs\character-reference-full-safe\recovery-map.json --network-recovery-map-path runtime\runs\character-reference-full-safe\network-recovery-map.json --output-path runtime\runs\character-reference-full-safe\recovery-cases.json
```

Preview or execute restoration from a recovery map:

```powershell
.\.venv\Scripts\trackingface-vl.exe restore-assets --recovery-map-path runtime\runs\character-reference-full-safe\recovery-map.json
.\.venv\Scripts\trackingface-vl.exe restore-assets --recovery-map-path runtime\runs\character-reference-full-safe\recovery-map.json --backup-root runtime\runs\character-reference-full-safe\restore-backups --execute
```

Important:

- `restore-assets` restores only safe `unique_match` items from the recovery map
- safe means the source image has the same width as the damaged Eagle asset and a strictly greater height
- `recovery-map` now resolves candidates in this order:
  - exact filename
  - normalized filename
  - same-folder candidate disambiguation for duplicate filenames
  - same-folder tail-token matching for renamed files such as `... 0087 6092391479.jpg`
- default mode is dry-run; use `--execute` to overwrite the current Eagle asset file
- before overwriting, the current damaged file is copied into the chosen backup root
- after restoring, the script refreshes `metadata.json` dimensions and deletes Eagle thumbnail files so they can be regenerated

Build a URL-backed recovery map from unresolved items that still keep an external page URL in Eagle metadata:

```powershell
.\.venv\Scripts\trackingface-vl.exe network-recovery-map --recovery-cases-path runtime\runs\character-reference-full-safe\recovery-cases.json --output-path runtime\runs\character-reference-full-safe\network-recovery-map.json
```

Restore assets from the network recovery map:

```powershell
.\.venv\Scripts\trackingface-vl.exe restore-network-assets --network-recovery-map-path runtime\runs\character-reference-full-safe\network-recovery-map.json
.\.venv\Scripts\trackingface-vl.exe restore-network-assets --network-recovery-map-path runtime\runs\character-reference-full-safe\network-recovery-map.json --backup-root runtime\runs\character-reference-full-safe\network-restore-backups --execute
```

Important:

- current network recovery support is intentionally narrow and only targets direct image galleries from `goddess247.com`
- `network-recovery-map` accepts either the legacy `--manual-review-path` payload or the newer `--recovery-cases-path` payload
- it reads Eagle `metadata.json` and uses the stored `url` field as the source page
- candidate matching is attempted in this order:
  - tail-token matching for filenames like `... 0006 1820854237.jpg`
  - sequence matching for filenames like `... 0001.jpg`
  - first-image cover fallback for filenames like `Folder Name.jpg` or `... (21P).jpg`
- `restore-network-assets` still enforces the same safety rule before overwrite:
  - source width must equal the current Eagle asset width
  - source height must be strictly greater than the current Eagle asset height
- items without a metadata `url`, or with a page that cannot be mapped safely, remain in manual review

## Current Defaults

- VLM backend: `auto`
- preferred VLM model: `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- Hugging Face endpoint: `https://hf-mirror.com`
- Ollama fallback model: `minicpm-v:latest`
