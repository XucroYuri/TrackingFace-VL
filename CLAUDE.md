# TrackingFace-VL — AI Agent Onboarding

## What It Is
Local-first Eagle image analysis and organization pipeline for detecting corner watermarks, analyzing faces (visibility, occlusion, age, gender), and writing Eagle tags/annotations.

## Stack
- Python 3.12 (Windows)
- InsightFace (onnxruntime-directml)
- SmolVLM2-2.2B-Instruct (CUDA via torch + transformers)
- Ollama (fallback backend)

## Quick Start
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e .[dev]
.\.venv\Scripts\trackingface-vl.exe doctor
```

## Key Commands
```powershell
trackingface-vl analyze --output-root runtime\runs\session-001 --limit 50
trackingface-vl apply --manifest-path runtime\runs\session-001\latest.json
trackingface-vl process-tree --root-folder-id <ID> --output-root runtime\runs\tree-session
```

## Architecture
- VLM backend: auto (transformers if CUDA, else ollama)
- Eagle integration via HTTP API on localhost:41596
- Process tree with resume support (state.json)
- Incident recovery pipeline for destructive crop fixes

## Requirements
- Windows + NVIDIA GPU
- Eagle running locally
- Hugging Face endpoint: https://hf-mirror.com (default)
