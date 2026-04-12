from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

from trackingface_vl.image_io import read_image
from trackingface_vl.models import FaceFinding

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
warnings.filterwarnings(
    "ignore",
    message="`estimate` is deprecated since version 0.26",
    category=FutureWarning,
)


class InsightFaceAnalyzer:
    def __init__(self, *, model_name: str = "buffalo_l") -> None:
        self.model_name = model_name
        self._app: Any | None = None

    def is_available(self) -> bool:
        try:
            self._get_app()
        except Exception:
            return False
        return True

    def analyze_image(self, image_path: Path) -> FaceFinding:
        image = read_image(image_path)
        faces = self._get_app().get(image)
        if not faces:
            return FaceFinding(face_count=0, face_visible=False, face_occluded=False)

        primary = max(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
        age = getattr(primary, "age", None)
        gender = getattr(primary, "gender", None)
        return FaceFinding(
            face_count=len(faces),
            face_visible=True,
            face_occluded=False,
            age_range=_age_to_range(age),
            gender_presentation=_gender_to_label(gender),
        )

    def _get_app(self) -> Any:
        if self._app is not None:
            return self._app

        from insightface.app import FaceAnalysis  # type: ignore

        providers = select_onnx_providers()
        app = FaceAnalysis(name=self.model_name, providers=providers)
        app.prepare(ctx_id=0 if uses_gpu_provider(providers) else -1, det_size=(640, 640))
        self._app = app
        return self._app


def available_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort  # type: ignore
    except Exception:
        return ["CPUExecutionProvider"]
    return list(ort.get_available_providers())


def select_onnx_providers(available: list[str] | None = None) -> list[str]:
    candidates = available or available_onnx_providers()
    preferred_order = [
        "DmlExecutionProvider",
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    ordered = [provider for provider in preferred_order if provider in candidates]
    ordered.extend(provider for provider in candidates if provider not in ordered)
    return ordered or ["CPUExecutionProvider"]


def uses_gpu_provider(providers: list[str]) -> bool:
    return any(provider != "CPUExecutionProvider" for provider in providers)


def _age_to_range(age: Any) -> str | None:
    if age is None:
        return None
    age_value = int(age)
    if age_value < 18:
        return "minor"
    if age_value < 30:
        return "young adult"
    if age_value < 45:
        return "adult"
    return "middle aged+"


def _gender_to_label(gender: Any) -> str | None:
    if gender is None:
        return None
    if int(gender) == 0:
        return "female"
    return "male"
