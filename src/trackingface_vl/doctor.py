from __future__ import annotations

from typing import Any

import requests


def build_doctor_report() -> list[str]:
    return [
        _probe_eagle(),
        _probe_ollama(),
        _probe_insightface(),
    ]


def _probe_eagle() -> str:
    try:
        response = requests.get("http://localhost:41595/api/application/info", timeout=5)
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
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        models = payload.get("models", [])
        return f"Ollama: ready (models={len(models)})"
    except Exception as exc:
        return f"Ollama: unavailable ({exc})"


def _probe_insightface() -> str:
    try:
        import insightface  # type: ignore  # noqa: F401

        return "InsightFace: installed"
    except Exception as exc:
        return f"InsightFace: unavailable ({exc})"
