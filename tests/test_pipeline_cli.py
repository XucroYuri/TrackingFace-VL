import json
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from trackingface_vl.cli import app
from trackingface_vl.models import EagleItem, FaceFinding


def test_analyze_command_writes_manifest(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)

    class DummyEagleClient:
        def list_items(self, *, limit: int = 100, offset: int = 0, folder_id: str | None = None):
            return [
                EagleItem(
                    item_id="ITEM1",
                    name="demo",
                    ext="jpg",
                    width=64,
                    height=64,
                    tags=[],
                    folders=["ROOT"],
                    file_path=str(image_path),
                )
            ]

    class DummyFaceAnalyzer:
        def analyze_image(self, image_path: Path) -> FaceFinding:
            return FaceFinding(
                face_count=1,
                face_visible=True,
                face_occluded=False,
                age_range="adult",
                gender_presentation="female",
            )

    class DummyVlmClient:
        def analyze_image(self, image_path: Path):
            return {
                "has_person": True,
                "face_visible": True,
                "face_occluded": False,
                "age_range": "adult",
                "gender_presentation": "female",
                "body_description": "slim build",
                "content_summary": "portrait",
                "nsfw_flag": False,
            }

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())
    monkeypatch.setattr("trackingface_vl.pipeline.build_face_analyzer", lambda: DummyFaceAnalyzer())
    monkeypatch.setattr("trackingface_vl.pipeline.build_vlm_client", lambda config: DummyVlmClient())

    output_root = tmp_path / "out"
    runner = CliRunner()
    result = runner.invoke(app, ["analyze", "--output-root", str(output_root), "--limit", "1"])

    assert result.exit_code == 0
    manifest_path = output_root / "latest.json"
    assert manifest_path.exists()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["summary"]["total"] == 1
    assert payload["items"][0]["decision"] == "keep_clear_face"


def test_apply_command_routes_archived_items(tmp_path: Path, monkeypatch) -> None:
    manifest_path = tmp_path / "latest.json"
    manifest_payload = {
        "config": {"root_folder_id": "ROOT"},
        "summary": {"total": 1, "decisions": {"archive_occluded_face": 1}},
        "items": [
            {
                "item_id": "ITEM1",
                "item_name": "demo",
                "file_path": str(tmp_path / "demo.jpg"),
                "watermark": {"status": "none", "crop_bounds": None, "coverage_ratio": 0.0, "centered": False},
                "face": {
                    "face_count": 1,
                    "face_visible": True,
                    "face_occluded": True,
                    "age_range": "adult",
                    "gender_presentation": "female",
                },
                "has_person": True,
                "content_summary": "portrait",
                "body_description": "slim build",
                "source_folder_ids": ["ROOT"],
                "decision": "archive_occluded_face",
                "target_folder": "Face Occluded",
                "tags": ["face:occluded", "decision:archive"],
                "annotation": "demo",
                "analysis_error": None,
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    calls: dict[str, list[tuple]] = {"ensure_child_folder": [], "add_tags": [], "add_to_folder": [], "remove_from_folder": [], "update_annotation": []}

    class DummyEagleClient:
        def ensure_child_folder(self, *, parent_folder_id: str, name: str) -> str:
            calls["ensure_child_folder"].append((parent_folder_id, name))
            return "ARCHIVE-FOLDER"

        def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
            calls["add_tags"].append((tuple(ids), tuple(tags)))

        def add_to_folder(self, *, ids: list[str], folder_id: str) -> None:
            calls["add_to_folder"].append((tuple(ids), folder_id))

        def remove_from_folder(self, *, ids: list[str], folder_id: str) -> None:
            calls["remove_from_folder"].append((tuple(ids), folder_id))

        def update_annotation(self, *, item_id: str, annotation: str) -> None:
            calls["update_annotation"].append((item_id, annotation))

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())

    runner = CliRunner()
    result = runner.invoke(app, ["apply", "--manifest-path", str(manifest_path)])

    assert result.exit_code == 0
    assert calls["ensure_child_folder"] == [("ROOT", "Face Occluded")]
    assert calls["add_to_folder"] == [(("ITEM1",), "ARCHIVE-FOLDER")]
    assert calls["remove_from_folder"] == [(("ITEM1",), "ROOT")]


def test_apply_command_does_not_crop_without_flag(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)

    manifest_path = tmp_path / "latest.json"
    manifest_payload = {
        "config": {"root_folder_id": None},
        "summary": {"total": 1, "decisions": {"keep_clear_face": 1}},
        "items": [
            {
                "item_id": "ITEM1",
                "item_name": "demo",
                "file_path": str(image_path),
                "watermark": {
                    "status": "crop",
                    "crop_bounds": {"x1": 10, "y1": 10, "x2": 40, "y2": 40},
                    "coverage_ratio": 0.1,
                    "centered": False,
                },
                "face": {
                    "face_count": 1,
                    "face_visible": True,
                    "face_occluded": False,
                    "age_range": "adult",
                    "gender_presentation": "female",
                },
                "has_person": True,
                "content_summary": "portrait",
                "body_description": "slim build",
                "source_folder_ids": [],
                "decision": "keep_clear_face",
                "target_folder": "Clear Face",
                "tags": [],
                "annotation": "",
                "analysis_error": None,
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    class DummyEagleClient:
        def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
            return None

        def update_annotation(self, *, item_id: str, annotation: str) -> None:
            return None

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())

    runner = CliRunner()
    result = runner.invoke(app, ["apply", "--manifest-path", str(manifest_path)])

    assert result.exit_code == 0
    unchanged = cv2.imread(str(image_path))
    assert unchanged.shape[:2] == (64, 64)
