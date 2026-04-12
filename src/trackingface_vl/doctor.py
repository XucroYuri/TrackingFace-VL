from __future__ import annotations

import importlib.util
from typing import Any

import requests

from trackingface_vl.config import AppConfig
from trackingface_vl.pipeline import resolve_vlm_backend
from trackingface_vl.vision.face_analysis import available_onnx_providers, select_onnx_providers
from trackingface_vl.vision.transformers_client import transformers_backend_state


def build_doctor_report(config: AppConfig | None = None) -> list[str]:
    runtime_config = config or AppConfig()
    return [
        _probe_eagle(),
        _probe_ollama(),
        _probe_insightface(),
        _probe_onnxruntime(),
        _probe_transformers(runtime_config),
    ]


def _probe_eagle() -> str:
    try:
        session = requests.Session()
        session.trust_env = False
        response = session.post(
            "http://127.0.0.1:41596/api/tools/call",
            json={"tool": "get_app_info", "params": {}},
            timeout=5,
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        data = payload.get("data", {})
        library_path = data.get("libraryPath", "unknown")
        version = data.get("version", "unknown")
        return f"Eagle: ready (version={version}, library={library_path})"
    except Exception as exc:
        return f"Eagle: unavailable ({exc})"


def _probe_ollama() -> str:
    try:
        session = requests.Session()
        session.trust_env = False
        response = session.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        models = payload.get("models", [])
        return f"Ollama: ready (models={len(models)})"
    except Exception as exc:
        return f"Ollama: unavailable ({exc})"


def _probe_insightface() -> str:
    try:
        if importlib.util.find_spec("insightface") is None:
            return "InsightFace: unavailable (not installed)"
        return "InsightFace: installed"
    except Exception as exc:
        return f"InsightFace: unavailable ({exc})"


def _probe_onnxruntime() -> str:
    try:
        available = available_onnx_providers()
        selected = select_onnx_providers(available)
        return f"ONNX Runtime: ready (available={available}, selected={selected})"
    except Exception as exc:
        return f"ONNX Runtime: unavailable ({exc})"


def _probe_transformers(config: AppConfig) -> str:
    state = transformers_backend_state()
    if not state.get("available"):
        return f"Transformers VLM: unavailable ({state.get('reason', 'unknown error')})"

    backend = resolve_vlm_backend(config)
    if state.get("cuda_available"):
        return (
            "Transformers VLM: ready "
            f"(backend={backend}, device={state.get('device_name')}, bf16={state.get('bf16_supported')}, endpoint={config.transformers_endpoint})"
        )
    return f"Transformers VLM: CPU-only (backend={backend})"
