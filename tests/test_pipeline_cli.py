import json
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from trackingface_vl.cli import app
from trackingface_vl.models import EagleItem, FaceFinding
from trackingface_vl.pipeline import apply_crop_to_asset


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


def test_apply_command_crops_and_refreshes_thumbnail(tmp_path: Path, monkeypatch) -> None:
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
                    "crop_bounds": {"x1": 0, "y1": 0, "x2": 64, "y2": 58},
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
    calls: list[tuple[str, str]] = []

    class DummyEagleClient:
        def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
            return None

        def update_annotation(self, *, item_id: str, annotation: str) -> None:
            return None

        def refresh_thumbnail(self, *, item_id: str) -> None:
            calls.append(("refresh_thumbnail", item_id))

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())

    runner = CliRunner()
    result = runner.invoke(app, ["apply", "--manifest-path", str(manifest_path), "--crop-assets"])

    assert result.exit_code == 0
    cropped = cv2.imread(str(image_path))
    assert cropped.shape[:2] == (58, 64)
    assert calls == [("refresh_thumbnail", "ITEM1")]


def test_apply_crop_to_asset_runs_one_cleanup_pass(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)

    cleanup_calls = {"count": 0}

    def fake_detect(_image: np.ndarray):
        mask = np.zeros((_image.shape[0], _image.shape[1]), dtype=np.uint8)
        mask[_image.shape[0] - 10:, :40] = 255
        return mask, [{"region": "bottom_left", "x1": 0, "y1": _image.shape[0] - 10, "x2": 40, "y2": _image.shape[0]}]

    def fake_crop(_image: np.ndarray, _mask: np.ndarray, *, boxes=None, options=None):
        cleanup_calls["count"] += 1
        return {
            "restored": _image[:-6, :].copy(),
            "meta": {"crop_bounds": {"x1": 0, "y1": 0, "x2": _image.shape[1], "y2": _image.shape[0] - 6}},
        }

    monkeypatch.setattr("trackingface_vl.pipeline.detect_corner_watermarks", fake_detect)
    monkeypatch.setattr("trackingface_vl.pipeline.crop_image_to_remove_corner_watermark", fake_crop)

    apply_crop_to_asset(image_path, {"x1": 0, "y1": 0, "x2": 64, "y2": 64})

    cropped = cv2.imread(str(image_path))
    assert cropped.shape[:2] == (58, 64)
    assert cleanup_calls["count"] == 1


def test_apply_crop_to_asset_skips_when_image_is_already_tighter_than_manifest(tmp_path: Path) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)

    apply_crop_to_asset(image_path, {"x1": 0, "y1": 0, "x2": 32, "y2": 32})

    unchanged = cv2.imread(str(image_path))
    assert unchanged.shape[:2] == (20, 20)


def test_apply_crop_to_asset_skips_top_edge_manifest_crop(tmp_path: Path) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)

    apply_crop_to_asset(image_path, {"x1": 0, "y1": 10, "x2": 64, "y2": 64})

    unchanged = cv2.imread(str(image_path))
    assert unchanged.shape[:2] == (64, 64)


def test_process_tree_command_invokes_tree_processor(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[str, Path, tuple[str, ...], int | None, bool, float, bool]] = []

    def fake_process_tree(
        *,
        config,
        root_folder_id: str,
        output_root: Path,
        folder_ids: list[str] | None = None,
        limit_folders: int | None = None,
        crop_assets: bool = False,
        cooldown_seconds: float = 0.0,
        release_resources: bool = True,
    ) -> dict[str, object]:
        calls.append((root_folder_id, output_root, tuple(folder_ids or []), limit_folders, crop_assets, cooldown_seconds, release_resources))
        return {"completed": 1}

    monkeypatch.setattr("trackingface_vl.cli.process_tree", fake_process_tree)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "process-tree",
            "--root-folder-id",
            "ROOT",
            "--output-root",
            str(tmp_path),
            "--folder-id",
            "A",
            "--limit-folders",
            "2",
            "--crop-assets",
            "--cooldown-seconds",
            "3",
        ],
    )

    assert result.exit_code == 0
    assert calls == [("ROOT", tmp_path, ("A",), 2, True, 3.0, True)]


def test_cleanup_folder_command_invokes_folder_cleanup(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[str, Path]] = []

    def fake_cleanup_eagle_folder(
        *,
        root_folder_id: str,
        output_root: Path,
        eagle_client=None,
        face_analyzer=None,
        vlm_client=None,
        config=None,
    ) -> dict[str, object]:
        calls.append((root_folder_id, output_root))
        return {"total": 1, "trashed": 0, "trashed_after_crop_recheck": 0, "cropped": 0, "kept": 1}

    monkeypatch.setattr("trackingface_vl.cli.cleanup_eagle_folder", fake_cleanup_eagle_folder)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "cleanup-folder",
            "--root-folder-id",
            "ROOT",
            "--output-root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert calls == [("ROOT", tmp_path)]
