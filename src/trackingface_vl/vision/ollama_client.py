from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import requests


DEFAULT_VLM_PROMPT = """
Analyze the image and respond with one JSON object only.
Required keys:
- has_person: boolean
- face_visible: boolean
- face_occluded: boolean
- age_range: string or null
- gender_presentation: string or null
- body_description: string
- content_summary: string
- nsfw_flag: boolean
""".strip()


class OllamaVisionClient:
    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "minicpm-v:latest",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def analyze_image(self, image_path: Path, *, prompt: str = DEFAULT_VLM_PROMPT) -> dict[str, Any]:
        image_bytes = image_path.read_bytes()
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [base64.b64encode(image_bytes).decode("ascii")],
            "stream": False,
        }
        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        return extract_json_object(str(body.get("response") or "{}"))


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("\n", 1)[0]
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    return json.loads(cleaned)

