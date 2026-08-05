# TrackingFace-VL - Eagle Image Analysis Pipeline
<!-- MANUAL: -->
## Purpose
Local-first Eagle image analysis and organization pipeline: watermark detection, face analysis (visibility/occlusion/age/gender), Eagle tag writing, and asset recovery.

## Key Files
| File | Role |
|------|------|
| `README.md` | Full documentation with command reference |
| `src/` | Core Python package |

## Subdirectories
_(flat structure)_

## For AI Agents
- Windows + Python 3.12 + NVIDIA GPU
- Eagle must be running on localhost:41596
- VLM backend: auto (transformers if CUDA, else ollama)
- Default model: SmolVLM2-2.2B-Instruct
- Key commands: analyze, apply, process-tree, incident-report, recovery-queue
- Install: `pip install -e .[dev]` after torch installation
- Hugging Face endpoint: https://hf-mirror.com

## Dependencies
- Python 3.12, torch, transformers, InsightFace, onnxruntime-directml
