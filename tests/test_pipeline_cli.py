import os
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

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())
    monkeypatch.setattr("trackingface_vl.pipeline.build_face_analyzer", lambda: DummyFaceAnalyzer())
    monkeypatch.setattr(
        "trackingface_vl.pipeline.build_vlm_client",
        lambda config: (_ for _ in ()).throw(AssertionError("visible face path should not build vlm client")),
    )

    output_root = tmp_path / "out"
    runner = CliRunner()
    result = runner.invoke(app, ["analyze", "--output-root", str(output_root), "--limit", "1"])

    assert result.exit_code == 0
    manifest_path = output_root / "latest.json"
    assert manifest_path.exists()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["schema_version"]
    assert payload["run_id"]
    assert payload["summary"]["total"] == 1
    assert payload["summary"]["cache_hits"] == 0
    assert payload["summary"]["cache_misses"] == 1
    assert payload["items"][0]["decision"] == "keep_clear_face"


def test_analyze_command_builds_vlm_only_when_face_detector_needs_fallback(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)
    build_calls = {"count": 0}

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
                face_count=0,
                face_visible=False,
                face_occluded=False,
                age_range=None,
                gender_presentation=None,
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
    monkeypatch.setattr(
        "trackingface_vl.pipeline.build_vlm_client",
        lambda config: build_calls.__setitem__("count", build_calls["count"] + 1) or DummyVlmClient(),
    )

    output_root = tmp_path / "out"
    runner = CliRunner()
    result = runner.invoke(app, ["analyze", "--output-root", str(output_root), "--limit", "1"])

    assert result.exit_code == 0
    payload = json.loads((output_root / "latest.json").read_text(encoding="utf-8"))
    assert build_calls["count"] == 1
    assert payload["items"][0]["has_person"] is True
    assert payload["items"][0]["content_summary"] == "portrait"


def test_analyze_command_reuses_cached_item_when_source_fingerprint_matches(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)
    stat = image_path.stat()

    output_root = tmp_path / "out"
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "latest.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": "run-old",
                "config": {"runtime": {"vlm_backend": "transformers"}},
                "summary": {"total": 1, "decisions": {"keep_clear_face": 1}},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "item_name": "demo",
                        "file_path": str(image_path),
                        "watermark": {"status": "none", "crop_bounds": None, "coverage_ratio": 0.0, "centered": False},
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
                        "source_folder_ids": ["ROOT"],
                        "decision": "keep_clear_face",
                        "decision_reason": "face is visible",
                        "decision_explanation": {"summary": "face is visible", "source": "decision_engine", "evidence": ["face_visible"]},
                        "target_folder": "Clear Face",
                        "tags": ["decision:keep"],
                        "annotation": "cached",
                        "analysis_error": None,
                        "warnings": [],
                        "source_fingerprint": {
                            "size_bytes": stat.st_size,
                            "modified_at_ns": stat.st_mtime_ns,
                            "width": 64,
                            "height": 64,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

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

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())
    monkeypatch.setattr(
        "trackingface_vl.pipeline.build_face_analyzer",
        lambda: (_ for _ in ()).throw(AssertionError("cache hit should not build face analyzer")),
    )
    monkeypatch.setattr(
        "trackingface_vl.pipeline.build_vlm_client",
        lambda config: (_ for _ in ()).throw(AssertionError("cache hit should not build vlm client")),
    )

    runner = CliRunner()
    result = runner.invoke(app, ["analyze", "--output-root", str(output_root), "--limit", "1"])

    assert result.exit_code == 0
    payload = json.loads((output_root / "latest.json").read_text(encoding="utf-8"))
    assert payload["summary"]["cache_hits"] == 1
    assert payload["summary"]["cache_misses"] == 0
    assert payload["items"][0]["decision"] == "keep_clear_face"
    assert payload["items"][0]["annotation"] == "cached"


def test_analyze_command_does_not_reuse_cached_analysis_error(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)
    stat = image_path.stat()

    output_root = tmp_path / "out"
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "latest.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": "run-old",
                "config": {"runtime": {"vlm_backend": "transformers"}},
                "summary": {"total": 1, "decisions": {"needs_review": 1}},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "item_name": "demo",
                        "file_path": str(image_path),
                        "watermark": {"status": "none", "crop_bounds": None, "coverage_ratio": 0.0, "centered": False},
                        "face": {
                            "face_count": 0,
                            "face_visible": False,
                            "face_occluded": False,
                            "age_range": None,
                            "gender_presentation": None,
                        },
                        "has_person": False,
                        "content_summary": "",
                        "body_description": "",
                        "source_folder_ids": ["ROOT"],
                        "decision": "needs_review",
                        "decision_reason": "cached failure",
                        "decision_explanation": {"summary": "cached failure", "source": "decision_engine", "evidence": ["analysis_error"]},
                        "target_folder": "Needs Review",
                        "tags": ["decision:review"],
                        "annotation": "cached error",
                        "analysis_error": "vlm unavailable",
                        "warnings": [],
                        "source_fingerprint": {
                            "size_bytes": stat.st_size,
                            "modified_at_ns": stat.st_mtime_ns,
                            "width": 64,
                            "height": 64,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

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

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())
    monkeypatch.setattr("trackingface_vl.pipeline.build_face_analyzer", lambda: DummyFaceAnalyzer())
    monkeypatch.setattr(
        "trackingface_vl.pipeline.build_vlm_client",
        lambda config: (_ for _ in ()).throw(AssertionError("visible face path should not build vlm client")),
    )

    runner = CliRunner()
    result = runner.invoke(app, ["analyze", "--output-root", str(output_root), "--limit", "1"])

    assert result.exit_code == 0
    payload = json.loads((output_root / "latest.json").read_text(encoding="utf-8"))
    assert payload["summary"]["cache_hits"] == 0
    assert payload["summary"]["cache_misses"] == 1
    assert payload["items"][0]["analysis_error"] is None
    assert payload["items"][0]["decision"] == "keep_clear_face"


def test_analyze_command_refreshes_cached_file_path_when_asset_moves(tmp_path: Path, monkeypatch) -> None:
    old_path = tmp_path / "old-name.jpg"
    new_path = tmp_path / "new-name.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(old_path), image)
    old_stat = old_path.stat()
    assert cv2.imwrite(str(new_path), image)
    os.utime(new_path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))

    output_root = tmp_path / "out"
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "latest.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": "run-old",
                "config": {"runtime": {"vlm_backend": "transformers"}},
                "summary": {"total": 1, "decisions": {"keep_clear_face": 1}},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "item_name": "old-demo",
                        "file_path": str(old_path),
                        "watermark": {"status": "none", "crop_bounds": None, "coverage_ratio": 0.0, "centered": False},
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
                        "source_folder_ids": ["OLD"],
                        "decision": "keep_clear_face",
                        "decision_reason": "face is visible",
                        "decision_explanation": {"summary": "face is visible", "source": "decision_engine", "evidence": ["face_visible"]},
                        "target_folder": "Clear Face",
                        "tags": ["decision:keep"],
                        "annotation": "cached",
                        "analysis_error": None,
                        "warnings": [],
                        "source_fingerprint": {
                            "size_bytes": old_stat.st_size,
                            "modified_at_ns": old_stat.st_mtime_ns,
                            "width": 64,
                            "height": 64,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class DummyEagleClient:
        def list_items(self, *, limit: int = 100, offset: int = 0, folder_id: str | None = None):
            return [
                EagleItem(
                    item_id="ITEM1",
                    name="new-demo",
                    ext="jpg",
                    width=64,
                    height=64,
                    tags=[],
                    folders=["NEW"],
                    file_path=str(new_path),
                )
            ]

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())
    monkeypatch.setattr(
        "trackingface_vl.pipeline.build_face_analyzer",
        lambda: (_ for _ in ()).throw(AssertionError("cache hit should not build face analyzer")),
    )
    monkeypatch.setattr(
        "trackingface_vl.pipeline.build_vlm_client",
        lambda config: (_ for _ in ()).throw(AssertionError("cache hit should not build vlm client")),
    )

    runner = CliRunner()
    result = runner.invoke(app, ["analyze", "--output-root", str(output_root), "--limit", "1"])

    assert result.exit_code == 0
    payload = json.loads((output_root / "latest.json").read_text(encoding="utf-8"))
    assert payload["summary"]["cache_hits"] == 1
    assert payload["items"][0]["file_path"] == str(new_path)
    assert payload["items"][0]["item_name"] == "new-demo"
    assert payload["items"][0]["source_folder_ids"] == ["NEW"]


def test_analyze_command_reads_full_folder_when_limit_is_unset(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)
    seen_limits: list[int | None] = []

    class DummyEagleClient:
        def list_items(self, *, limit: int | None = 100, offset: int = 0, folder_id: str | None = None):
            seen_limits.append(limit)
            all_items = [
                EagleItem(
                    item_id=f"ITEM{index}",
                    name=f"demo-{index}",
                    ext="jpg",
                    width=64,
                    height=64,
                    tags=[],
                    folders=["ROOT"],
                    file_path=str(image_path),
                )
                for index in range(101)
            ]
            return all_items if limit is None else all_items[:limit]

    class DummyFaceAnalyzer:
        def analyze_image(self, image_path: Path) -> FaceFinding:
            return FaceFinding(
                face_count=1,
                face_visible=True,
                face_occluded=False,
                age_range="adult",
                gender_presentation="female",
            )

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())
    monkeypatch.setattr("trackingface_vl.pipeline.build_face_analyzer", lambda: DummyFaceAnalyzer())
    monkeypatch.setattr(
        "trackingface_vl.pipeline.build_vlm_client",
        lambda config: object(),
    )

    output_root = tmp_path / "out"
    runner = CliRunner()
    result = runner.invoke(app, ["analyze", "--output-root", str(output_root)])

    assert result.exit_code == 0
    payload = json.loads((output_root / "latest.json").read_text(encoding="utf-8"))
    assert seen_limits == [None]
    assert payload["summary"]["total"] == 101
    assert payload["summary"]["cache_misses"] == 101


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
    calls: list[tuple[str, Path, tuple[str, ...], int | None, bool, bool, float, bool]] = []

    def fake_process_tree(
        *,
        config,
        root_folder_id: str,
        output_root: Path,
        folder_ids: list[str] | None = None,
        limit_folders: int | None = None,
        crop_assets: bool = False,
        allow_warnings: bool = False,
        cooldown_seconds: float = 0.0,
        release_resources: bool = True,
    ) -> dict[str, object]:
        calls.append((root_folder_id, output_root, tuple(folder_ids or []), limit_folders, crop_assets, allow_warnings, cooldown_seconds, release_resources))
        return {"completed": 1, "processed_items": 7, "cache_hits": 3, "cache_misses": 4}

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
    assert calls == [("ROOT", tmp_path, ("A",), 2, True, False, 3.0, True)]
    assert "items=7" in result.stdout
    assert "cache_hits=3" in result.stdout
    assert "cache_misses=4" in result.stdout


def test_process_tree_command_uses_config_path(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "trackingface-config.json"
    config_path.write_text('{"vlm_backend":"ollama","ollama_model":"configured-model"}', encoding="utf-8")
    seen: dict[str, str] = {}

    def fake_process_tree(
        *,
        config,
        root_folder_id: str,
        output_root: Path,
        folder_ids: list[str] | None = None,
        limit_folders: int | None = None,
        crop_assets: bool = False,
        allow_warnings: bool = False,
        cooldown_seconds: float = 0.0,
        release_resources: bool = True,
    ) -> dict[str, object]:
        seen["vlm_backend"] = config.vlm_backend
        seen["ollama_model"] = config.ollama_model
        return {"completed": 1}

    monkeypatch.setattr("trackingface_vl.cli.process_tree", fake_process_tree)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "process-tree",
            "--config-path",
            str(config_path),
            "--root-folder-id",
            "ROOT",
            "--output-root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert seen == {"vlm_backend": "ollama", "ollama_model": "configured-model"}


def test_process_tree_command_forwards_allow_warnings(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, bool] = {}

    def fake_process_tree(
        *,
        config,
        root_folder_id: str,
        output_root: Path,
        folder_ids: list[str] | None = None,
        limit_folders: int | None = None,
        crop_assets: bool = False,
        allow_warnings: bool = False,
        cooldown_seconds: float = 0.0,
        release_resources: bool = True,
    ) -> dict[str, object]:
        seen["allow_warnings"] = allow_warnings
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
            "--allow-warnings",
        ],
    )

    assert result.exit_code == 0
    assert seen == {"allow_warnings": True}


def test_review_queue_command_writes_output(tmp_path: Path) -> None:
    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": "run-123",
                "generated_at": "2026-04-14T03:00:00+08:00",
                "items": [
                    {
                        "item_id": "ITEM-1",
                        "item_name": "needs review",
                        "decision": "needs_review",
                        "target_folder": "Needs Review",
                        "warnings": ["watermark_review_required"],
                        "analysis_error": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "review-queue.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "review-queue",
            "--manifest-path",
            str(manifest_path),
            "--output-path",
            str(output_path),
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"]
    assert payload["run_id"]
    assert payload["generated_at"]
    assert payload["provenance"]["source_manifest_run_id"] == "run-123"
    assert payload["summary"]["total_cases"] == 1
    assert payload["items"][0]["item_id"] == "ITEM-1"


def test_eval_command_writes_report(tmp_path: Path) -> None:
    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": "run-123",
                "generated_at": "2026-04-14T03:00:00+08:00",
                "config": {"runtime": {"vlm_backend": "transformers"}},
                "items": [
                    {
                        "item_id": "ITEM-1",
                        "decision": "keep_clear_face",
                        "warnings": ["watermark_review_required"],
                        "analysis_error": None,
                    },
                    {
                        "item_id": "ITEM-2",
                        "decision": "needs_review",
                        "warnings": [],
                        "analysis_error": "vlm unavailable",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "eval-report.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "eval",
            "--manifest-path",
            str(manifest_path),
            "--output-path",
            str(output_path),
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"]
    assert payload["summary"]["total_items"] == 2
    assert payload["summary"]["analysis_error_count"] == 1
    assert payload["runtime"]["vlm_backend"] == "transformers"
    assert payload["provenance"]["source_manifest_run_id"] == "run-123"


def test_eval_command_reads_real_analyze_manifest(tmp_path: Path, monkeypatch) -> None:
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
            }

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())
    monkeypatch.setattr("trackingface_vl.pipeline.build_face_analyzer", lambda: DummyFaceAnalyzer())
    monkeypatch.setattr("trackingface_vl.pipeline.build_vlm_client", lambda config: DummyVlmClient())
    monkeypatch.setattr("trackingface_vl.pipeline.resolve_vlm_backend", lambda config: "transformers")

    runner = CliRunner()
    output_root = tmp_path / "out"
    analyze_result = runner.invoke(app, ["analyze", "--output-root", str(output_root), "--limit", "1"])
    assert analyze_result.exit_code == 0

    manifest_path = output_root / "latest.json"
    report_path = tmp_path / "eval-report.json"
    eval_result = runner.invoke(
        app,
        [
            "eval",
            "--manifest-path",
            str(manifest_path),
            "--output-path",
            str(report_path),
        ],
    )

    assert eval_result.exit_code == 0
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["schema_version"]
    assert payload["run_id"]
    assert payload["generated_at"]
    assert payload["provenance"]["source_manifest_run_id"]
    assert payload["runtime"]["vlm_backend"] == "transformers"
    assert payload["summary"]["total_items"] == 1


def test_compare_runs_command_writes_diff(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(
        json.dumps(
            {
                "run_id": "run-base",
                "generated_at": "2026-04-14T01:00:00+08:00",
                "summary": {"total": 2},
                "items": [
                    {"item_id": "ITEM-1", "decision": "keep_clear_face", "warnings": []},
                    {"item_id": "ITEM-2", "decision": "needs_review", "warnings": []},
                ],
            }
        ),
        encoding="utf-8",
    )
    candidate_path.write_text(
        json.dumps(
            {
                "run_id": "run-candidate",
                "generated_at": "2026-04-14T02:00:00+08:00",
                "summary": {"total": 3},
                "items": [
                    {"item_id": "ITEM-1", "decision": "archive_occluded_face", "warnings": ["face_detector_unavailable"]},
                    {"item_id": "ITEM-3", "decision": "keep_clear_face", "warnings": []},
                ],
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "run-diff.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "compare-runs",
            "--baseline-path",
            str(baseline_path),
            "--candidate-path",
            str(candidate_path),
            "--output-path",
            str(output_path),
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"]
    assert payload["run_id"]
    assert payload["generated_at"]
    assert payload["summary"]["added_item_ids"] == ["ITEM-3"]
    assert payload["summary"]["removed_item_ids"] == ["ITEM-2"]
    assert payload["summary"]["changed_decisions"][0]["item_id"] == "ITEM-1"
    assert payload["baseline_run_id"] == "run-base"
    assert payload["baseline_generated_at"] == "2026-04-14T01:00:00+08:00"
    assert payload["candidate_run_id"] == "run-candidate"
    assert payload["candidate_generated_at"] == "2026-04-14T02:00:00+08:00"


def test_replay_manifest_command_writes_replayed_manifest(tmp_path: Path) -> None:
    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": "run-123",
                "config": {"root_folder_id": "ROOT"},
                "items": [
                    {
                        "item_id": "ITEM-1",
                        "item_name": "demo",
                        "file_path": "demo.jpg",
                        "watermark": {"status": "none", "crop_bounds": None},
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
                        "decision": None,
                        "decision_reason": None,
                        "decision_explanation": None,
                        "target_folder": None,
                        "tags": [],
                        "annotation": None,
                        "analysis_error": None,
                        "warnings": [],
                        "source_fingerprint": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "replayed.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "replay-manifest",
            "--manifest-path",
            str(manifest_path),
            "--output-path",
            str(output_path),
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["items"][0]["decision"] == "keep_clear_face"
    assert payload["config"]["runtime"]["replay_of_run_id"] == "run-123"


def test_apply_command_rejects_mismatched_schema_version(tmp_path: Path, monkeypatch) -> None:
    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "config": {"root_folder_id": None},
                "summary": {"total": 1},
                "items": [],
            }
        ),
        encoding="utf-8",
    )

    class DummyEagleClient:
        def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
            return None

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())

    runner = CliRunner()
    result = runner.invoke(app, ["apply", "--manifest-path", str(manifest_path)])

    assert result.exit_code != 0
    assert "schema_version" in result.stdout


def test_apply_command_rejects_warning_items_without_override(tmp_path: Path, monkeypatch) -> None:
    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "config": {"root_folder_id": None},
                "summary": {"total": 1},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "item_name": "demo",
                        "file_path": str(tmp_path / "demo.jpg"),
                        "watermark": {"status": "review", "crop_bounds": None, "coverage_ratio": 0.1, "centered": False},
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
                        "decision_reason": "face is visible",
                        "decision_explanation": {"summary": "face is visible", "source": "decision_engine", "evidence": ["face_visible"]},
                        "target_folder": "Clear Face",
                        "tags": [],
                        "annotation": "",
                        "analysis_error": None,
                        "warnings": ["watermark_review_required"],
                        "source_fingerprint": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class DummyEagleClient:
        def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
            return None

        def update_annotation(self, *, item_id: str, annotation: str) -> None:
            return None

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())

    runner = CliRunner()
    result = runner.invoke(app, ["apply", "--manifest-path", str(manifest_path)])

    assert result.exit_code != 0
    assert "warnings" in result.stdout


def test_apply_command_allows_warning_items_with_override(tmp_path: Path, monkeypatch) -> None:
    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "config": {"root_folder_id": None},
                "summary": {"total": 1},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "item_name": "demo",
                        "file_path": str(tmp_path / "demo.jpg"),
                        "watermark": {"status": "review", "crop_bounds": None, "coverage_ratio": 0.1, "centered": False},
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
                        "decision_reason": "face is visible",
                        "decision_explanation": {"summary": "face is visible", "source": "decision_engine", "evidence": ["face_visible"]},
                        "target_folder": "Clear Face",
                        "tags": [],
                        "annotation": "",
                        "analysis_error": None,
                        "warnings": ["watermark_review_required"],
                        "source_fingerprint": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    class DummyEagleClient:
        def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
            calls.append((tuple(ids), tuple(tags)))

        def update_annotation(self, *, item_id: str, annotation: str) -> None:
            return None

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())

    runner = CliRunner()
    result = runner.invoke(app, ["apply", "--manifest-path", str(manifest_path), "--allow-warnings"])

    assert result.exit_code == 0
    assert calls == []


def test_apply_command_uses_config_path(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "trackingface-config.json"
    config_path.write_text('{"eagle_base_url":"http://localhost:9999"}', encoding="utf-8")
    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps({"schema_version": "2.0", "config": {"root_folder_id": None}, "summary": {"total": 0}, "items": []}),
        encoding="utf-8",
    )
    seen: dict[str, str] = {}

    def fake_apply_manifest(*, config, manifest_path: Path, crop_assets: bool = False, allow_warnings: bool = False):
        seen["eagle_base_url"] = config.eagle_base_url
        return {"total": 0}

    monkeypatch.setattr("trackingface_vl.cli.apply_manifest", fake_apply_manifest)

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["apply", "--config-path", str(config_path), "--manifest-path", str(manifest_path)],
    )

    assert result.exit_code == 0
    assert seen == {"eagle_base_url": "http://localhost:9999"}


def test_apply_command_rejects_source_fingerprint_drift(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((32, 32, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)
    stat = image_path.stat()

    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "config": {"root_folder_id": None},
                "summary": {"total": 1},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "item_name": "demo",
                        "file_path": str(image_path),
                        "watermark": {"status": "none", "crop_bounds": None, "coverage_ratio": 0.0, "centered": False},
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
                        "decision_reason": "face is visible",
                        "decision_explanation": {"summary": "face is visible", "source": "decision_engine", "evidence": ["face_visible"]},
                        "target_folder": "Clear Face",
                        "tags": [],
                        "annotation": "",
                        "analysis_error": None,
                        "warnings": [],
                        "source_fingerprint": {
                            "size_bytes": stat.st_size + 1,
                            "modified_at_ns": stat.st_mtime_ns,
                            "width": 32,
                            "height": 32,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class DummyEagleClient:
        def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
            return None

        def update_annotation(self, *, item_id: str, annotation: str) -> None:
            return None

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())

    runner = CliRunner()
    result = runner.invoke(app, ["apply", "--manifest-path", str(manifest_path)])

    assert result.exit_code != 0
    assert "fingerprint drift" in result.stdout


def test_apply_command_accepts_matching_source_fingerprint(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "demo.jpg"
    image = np.full((32, 32, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)
    stat = image_path.stat()

    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "config": {"root_folder_id": None},
                "summary": {"total": 1},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "item_name": "demo",
                        "file_path": str(image_path),
                        "watermark": {"status": "none", "crop_bounds": None, "coverage_ratio": 0.0, "centered": False},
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
                        "decision_reason": "face is visible",
                        "decision_explanation": {"summary": "face is visible", "source": "decision_engine", "evidence": ["face_visible"]},
                        "target_folder": "Clear Face",
                        "tags": [],
                        "annotation": "",
                        "analysis_error": None,
                        "warnings": [],
                        "source_fingerprint": {
                            "size_bytes": stat.st_size,
                            "modified_at_ns": stat.st_mtime_ns,
                            "width": 32,
                            "height": 32,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class DummyEagleClient:
        def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
            return None

        def update_annotation(self, *, item_id: str, annotation: str) -> None:
            return None

    monkeypatch.setattr("trackingface_vl.pipeline.build_eagle_client", lambda config: DummyEagleClient())

    runner = CliRunner()
    result = runner.invoke(app, ["apply", "--manifest-path", str(manifest_path)])

    assert result.exit_code == 0
