from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from trackingface_vl.model_store import (
    download_model_repo,
    resolve_model_store_dir,
    using_project_model_store,
)
from trackingface_vl.vision.ollama_client import DEFAULT_VLM_PROMPT, extract_json_object


class TransformersVisionClient:
    def __init__(
        self,
        *,
        model: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        endpoint: str | None = None,
        model_store_dir: Path | str = Path("runtime/models/transformers-vlm"),
        device: str = "cuda",
        max_new_tokens: int = 192,
    ) -> None:
        self.model_name = model
        self.endpoint = endpoint
        self.model_store_dir = resolve_model_store_dir(model_store_dir)
        self.device_preference = device
        self.max_new_tokens = max_new_tokens
        self._processor: Any | None = None
        self._model: Any | None = None
        self._model_path: str | None = None
        self._torch: Any | None = None
        self._device: Any | None = None
        self._dtype: Any | None = None

    def analyze_image(self, image_path: Path, *, prompt: str = DEFAULT_VLM_PROMPT) -> dict[str, Any]:
        processor, model, torch_module, device, dtype = self._load_runtime()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": str(image_path)},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = _move_inputs_to_device(inputs, torch_module=torch_module, device=device, dtype=dtype)

        with torch_module.inference_mode():
            generated_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
            )

        prompt_tokens = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
        completion_ids = generated_ids[:, prompt_tokens:] if prompt_tokens else generated_ids
        generated_text = processor.batch_decode(completion_ids, skip_special_tokens=True)[0]
        return extract_json_object(generated_text)

    def _load_runtime(self) -> tuple[Any, Any, Any, Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._processor, self._model, self._torch, self._device, self._dtype

        try:
            from huggingface_hub import snapshot_download
            from huggingface_hub.utils import disable_progress_bars as disable_hf_progress_bars
            from huggingface_hub.utils.logging import set_verbosity_error as set_hf_verbosity_error
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            from transformers.utils.logging import disable_progress_bar, set_verbosity_error
        except Exception as exc:  # pragma: no cover - exercised in runtime
            raise RuntimeError("transformers backend is unavailable") from exc

        disable_hf_progress_bars()
        set_hf_verbosity_error()
        disable_progress_bar()
        set_verbosity_error()

        if self.device_preference.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for transformers backend")

        device = torch.device(self.device_preference)
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        model_path = self._resolve_model_path(snapshot_download)
        with using_project_model_store(self.model_store_dir, endpoint=self.endpoint):
            processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                trust_remote_code=True,
                dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
        model.to(device)
        model.eval()

        self._processor = processor
        self._model = model
        self._torch = torch
        self._device = device
        self._dtype = dtype
        return processor, model, torch, device, dtype

    def _resolve_model_path(self, snapshot_download: Any) -> str:
        if self._model_path is not None:
            return self._model_path

        candidate = Path(self.model_name)
        if candidate.exists():
            self._model_path = str(candidate)
            return self._model_path

        self._model_path = str(
            download_model_repo(
                repo_id=self.model_name,
                model_store_dir=self.model_store_dir,
                endpoint=self.endpoint,
                snapshot_download=snapshot_download,
            )
        )
        return self._model_path


def transformers_backend_state() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "reason": f"torch unavailable: {exc}"}

    return {
        "available": True,
        "endpoint": os.environ.get("HF_ENDPOINT"),
        "hf_hub_cache": os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE"),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    }


def should_prefer_transformers_backend(state: dict[str, Any] | None = None) -> bool:
    runtime = state or transformers_backend_state()
    return bool(runtime.get("available")) and bool(runtime.get("cuda_available"))


def _move_inputs_to_device(inputs: Any, *, torch_module: Any, device: Any, dtype: Any) -> Any:
    for key, value in inputs.items():
        if not hasattr(value, "to"):
            continue
        if torch_module.is_floating_point(value):
            inputs[key] = value.to(device=device, dtype=dtype)
        else:
            inputs[key] = value.to(device=device)
    return inputs
