from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from typing import Any

import requests

from trackingface_vl.artifact_metadata import build_artifact_metadata
from trackingface_vl.config import AppConfig


def build_doctor_report(config: AppConfig | None = None) -> list[str]:
    runtime_config = config or AppConfig()
    return [
        _probe_eagle(runtime_config),
        _probe_ollama(runtime_config),
        _probe_insightface(),
        _probe_onnxruntime(),
        _probe_transformers(runtime_config),
    ]


def build_doctor_payload(config: AppConfig | None = None) -> dict[str, object]:
    checks = [_parse_doctor_line(line) for line in build_doctor_report(config)]
    ready_checks = sum(1 for check in checks if check["status"] == "ready")
    return {
        **build_artifact_metadata(prefix="doctor-report"),
        "summary": {
            "total_checks": len(checks),
            "ready_checks": ready_checks,
        },
        "checks": checks,
    }


def _probe_eagle(config: AppConfig) -> str:
    try:
        session = requests.Session()
        session.trust_env = False
        response = session.post(
            f"{config.eagle_tool_url}/api/tools/call",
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


def _probe_ollama(config: AppConfig) -> str:
    try:
        session = requests.Session()
        session.trust_env = False
        response = session.get(f"{config.ollama_base_url}/api/tags", timeout=5)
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
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import json, onnxruntime as ort; "
                    "preferred=['DmlExecutionProvider','CUDAExecutionProvider','ROCMExecutionProvider','CoreMLExecutionProvider','CPUExecutionProvider']; "
                    "available=list(ort.get_available_providers()); "
                    "selected=[provider for provider in preferred if provider in available] + [provider for provider in available if provider not in preferred]; "
                    "print(json.dumps({'available': available, 'selected': selected or ['CPUExecutionProvider']}))"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "ONNX Runtime: unavailable (provider probe timed out)"
    except Exception as exc:
        return f"ONNX Runtime: unavailable ({exc})"

    if probe.returncode != 0:
        detail = (probe.stderr or probe.stdout or "probe failed").strip()
        return f"ONNX Runtime: unavailable ({detail})"

    try:
        payload = json.loads(probe.stdout)
        available = payload["available"]
        selected = payload["selected"]
    except Exception as exc:
        return f"ONNX Runtime: unavailable ({exc})"

    try:
        return f"ONNX Runtime: ready (available={available}, selected={selected})"
    except Exception as exc:
        return f"ONNX Runtime: unavailable ({exc})"


def _probe_transformers(config: AppConfig) -> str:
    try:
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import json; "
                    "import torch; "
                    "payload = {"
                    "'available': True, "
                    "'cuda_available': bool(torch.cuda.is_available()), "
                    "'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "
                    "'bf16_supported': bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False"
                    "}; "
                    "print(json.dumps(payload))"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "Transformers VLM: unavailable (backend probe timed out)"
    except Exception as exc:
        return f"Transformers VLM: unavailable ({exc})"

    if probe.returncode != 0:
        detail = (probe.stderr or probe.stdout or "probe failed").strip()
        return f"Transformers VLM: unavailable ({detail})"

    try:
        state = json.loads(probe.stdout)
    except Exception as exc:
        return f"Transformers VLM: unavailable ({exc})"

    if not state.get("available"):
        return "Transformers VLM: unavailable (probe returned unavailable)"

    backend = _resolve_report_backend(config, state)
    if state.get("cuda_available"):
        return (
            "Transformers VLM: ready "
            f"(backend={backend}, device={state.get('device_name')}, bf16={state.get('bf16_supported')}, endpoint={config.transformers_endpoint})"
        )
    return f"Transformers VLM: CPU-only (backend={backend})"


def _resolve_report_backend(config: AppConfig, state: dict[str, Any]) -> str:
    backend = config.vlm_backend.strip().lower()
    if backend in {"transformers", "ollama"}:
        return backend
    return "transformers" if state.get("cuda_available") else "ollama"


def _parse_doctor_line(line: str) -> dict[str, str]:
    component, _, detail = line.partition(": ")
    status = "unknown"
    detail_text = detail
    if detail.startswith("ready"):
        status = "ready"
    elif detail.startswith("unavailable"):
        status = "unavailable"
    elif detail.startswith("installed"):
        status = "installed"
    elif detail.startswith("CPU-only"):
        status = "cpu_only"
    return {
        "component": component,
        "status": status,
        "detail": detail_text,
    }
