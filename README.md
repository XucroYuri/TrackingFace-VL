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

Notes:

- On Windows, `python-certifi-win32` is installed to let `huggingface_hub` use the system certificate store.
- The default Hugging Face endpoint is `https://hf-mirror.com`, which works better in the current network environment.
- The first `transformers` run downloads `HuggingFaceTB/SmolVLM2-2.2B-Instruct` into the local Hugging Face cache. Later runs reuse the cached model.

## Doctor

```powershell
.\.venv\Scripts\trackingface-vl.exe doctor
```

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

Useful options:

- `--vlm-backend transformers|ollama|auto`
- `--transformers-model <repo-or-local-path>`
- `--transformers-endpoint <mirror-url>`
- `--ollama-model <model-name>`

Output:

- `results.jsonl`
- `latest.json`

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

## Current Defaults

- VLM backend: `auto`
- preferred VLM model: `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- Hugging Face endpoint: `https://hf-mirror.com`
- Ollama fallback model: `minicpm-v:latest`
