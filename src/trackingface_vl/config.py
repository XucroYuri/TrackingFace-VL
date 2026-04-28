from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AppConfig:
    eagle_base_url: str = "http://localhost:41595"
    eagle_tool_url: str = "http://127.0.0.1:41596"
    ollama_base_url: str = "http://localhost:11434"
    vlm_backend: str = "auto"
    ollama_model: str = "minicpm-v:latest"
    ollama_timeout_seconds: float = 60.0
    transformers_model: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    transformers_endpoint: str | None = "https://hf-mirror.com"
    transformers_device: str = "cuda"
    transformers_max_new_tokens: int = 192
    runtime_root: Path = Path("runtime")
    transformers_model_store: Path = Path("runtime/models/transformers-vlm")
