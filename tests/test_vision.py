from pathlib import Path

import cv2
import numpy as np

from trackingface_vl.config import AppConfig
from trackingface_vl.pipeline import analyze_single_item, resolve_vlm_backend
from trackingface_vl.models import EagleItem, FaceFinding
from trackingface_vl.vision.analyzer import merge_face_findings
from trackingface_vl.vision.face_analysis import select_onnx_providers, uses_gpu_provider
from trackingface_vl.vision.ollama_client import extract_json_object


def test_extract_json_object_from_markdown_fence() -> None:
    payload = extract_json_object("```json\n{\"face_visible\": true}\n```")
    assert payload["face_visible"] is True


def test_extract_json_object_from_surrounding_text() -> None:
    payload = extract_json_object("assistant\n{\"face_visible\": true, \"face_occluded\": false}\nDone.")
    assert payload["face_occluded"] is False


def test_merge_face_findings_prefers_detector_count_and_vlm_occlusion() -> None:
    detector_finding = FaceFinding(
        face_count=1,
        face_visible=True,
        face_occluded=False,
        age_range="adult",
        gender_presentation="female",
    )

    merged = merge_face_findings(
        detector_finding,
        {
            "face_visible": True,
            "face_occluded": True,
            "age_range": "young adult",
            "gender_presentation": "woman",
        },
    )

    assert merged.face_count == 1
    assert merged.face_visible is True
    assert merged.face_occluded is True
    assert merged.age_range == "adult"
    assert merged.gender_presentation == "female"


def test_merge_face_findings_keeps_detector_visible_when_vlm_says_false() -> None:
    detector_finding = FaceFinding(
        face_count=1,
        face_visible=True,
        face_occluded=False,
        age_range="adult",
        gender_presentation="female",
    )

    merged = merge_face_findings(
        detector_finding,
        {
            "face_visible": False,
            "face_occluded": False,
            "age_range": "adult",
            "gender_presentation": "female",
        },
    )

    assert merged.face_visible is True


def test_select_onnx_providers_prefers_gpu_execution() -> None:
    providers = select_onnx_providers(["CPUExecutionProvider", "DmlExecutionProvider"])

    assert providers == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert uses_gpu_provider(providers) is True


def test_resolve_vlm_backend_prefers_transformers_when_gpu_is_available(monkeypatch) -> None:
    monkeypatch.setattr(
        "trackingface_vl.pipeline.transformers_backend_state",
        lambda: {
            "available": True,
            "cuda_available": True,
            "device_count": 1,
            "device_name": "RTX",
            "bf16_supported": True,
        },
    )

    config = AppConfig()

    assert resolve_vlm_backend(config) == "transformers"


def test_transformers_backend_state_reports_cache_path(monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", "/tmp/hf-cache")

    state = transformers_backend_state()

    if state["available"]:
        assert state["hf_hub_cache"] == "/tmp/hf-cache"


def test_analyze_single_item_skips_vlm_when_detector_confident_clear_face(tmp_path: Path) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)
    item = EagleItem(
        item_id="ITEM1",
        name="demo",
        ext="jpg",
        width=64,
        height=64,
        tags=[],
        folders=["ROOT"],
        file_path=str(image_path),
    )

    class DummyFaceAnalyzer:
        def analyze_image(self, path: Path) -> FaceFinding:
            return FaceFinding(
                face_count=1,
                face_visible=True,
                face_occluded=False,
                age_range="adult",
                gender_presentation="female",
            )

    class CountingVlm:
        def __init__(self) -> None:
            self.calls = 0

        def analyze_image(self, path: Path):
            self.calls += 1
            return {"has_person": True}

    vlm = CountingVlm()

    record = analyze_single_item(item, face_analyzer=DummyFaceAnalyzer(), vlm_client=vlm)

    assert record.decision == "keep_clear_face"
    assert record.has_person is True
    assert record.face.face_visible is True
    assert vlm.calls == 0
