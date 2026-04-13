import json
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from trackingface_vl.cli import app
from trackingface_vl.recovery_sources import build_recovery_map, index_source_roots, restore_from_recovery_map


def _write_image(path: Path, *, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _write_incident_report(path: Path, *, file_name: str, item_id: str = "ITEM1", file_path: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_root": str(path.parent),
        "summary": {"affected_folders": 1, "affected_items": 1},
        "folders": [
            {
                "folder_id": "A",
                "folder_name": "Folder A",
                "manifest_path": "runtime/runs/a/latest.json",
                "state_status": "affected_completed",
                "incident_count": 1,
                "incidents": [
                    {
                        "item_id": item_id,
                        "item_name": "bad",
                        "file_path": file_path or file_name,
                        "crop_bounds": {"x1": 0, "y1": 12, "x2": 100, "y2": 100},
                        "incident_types": ["top_edge_removed"],
                    }
                ],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_index_source_roots_indexes_only_supported_images(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    _write_image(source_root / "a.jpg")
    _write_image(source_root / "b.png")
    (source_root / "note.txt").write_text("x", encoding="utf-8")

    index = index_source_roots([source_root])

    names = sorted(entry["file_name"] for entry in index["entries"])
    assert names == ["a.jpg", "b.png"]


def test_build_recovery_map_classifies_unique_ambiguous_and_missing(tmp_path: Path) -> None:
    incident_report_path = tmp_path / "incident-report.json"
    _write_incident_report(incident_report_path, file_name="target.jpg", file_path=str(tmp_path / "damaged" / "target.jpg"))
    incident_report = json.loads(incident_report_path.read_text(encoding="utf-8"))

    unique_root = tmp_path / "unique"
    ambiguous_a = tmp_path / "ambiguous-a"
    ambiguous_b = tmp_path / "ambiguous-b"
    _write_image(unique_root / "target.jpg")
    _write_image(ambiguous_a / "dup.jpg")
    _write_image(ambiguous_b / "dup.jpg")

    incident_report["folders"][0]["incidents"] = [
        {**incident_report["folders"][0]["incidents"][0], "item_id": "UNIQUE", "file_path": str(tmp_path / "damaged" / "target.jpg")},
        {**incident_report["folders"][0]["incidents"][0], "item_id": "AMBIG", "file_path": str(tmp_path / "damaged" / "dup.jpg")},
        {**incident_report["folders"][0]["incidents"][0], "item_id": "MISS", "file_path": str(tmp_path / "damaged" / "missing.jpg")},
    ]

    source_index = index_source_roots([unique_root, ambiguous_a, ambiguous_b])
    recovery_map = build_recovery_map(incident_report=incident_report, source_index=source_index)

    assert recovery_map["summary"]["unique_matches"] == 1
    assert recovery_map["summary"]["ambiguous_matches"] == 1
    assert recovery_map["summary"]["missing_matches"] == 1
    by_item = {entry["item_id"]: entry for entry in recovery_map["items"]}
    assert by_item["UNIQUE"]["match_status"] == "unique_match"
    assert len(by_item["UNIQUE"]["source_candidates"]) == 1
    assert by_item["AMBIG"]["match_status"] == "ambiguous"
    assert len(by_item["AMBIG"]["source_candidates"]) == 2
    assert by_item["MISS"]["match_status"] == "missing"


def test_build_recovery_map_adds_dimension_safety_for_unique_match(tmp_path: Path) -> None:
    incident_report_path = tmp_path / "incident-report.json"
    damaged_path = tmp_path / "damaged" / "target.jpg"
    _write_image(damaged_path, size=(80, 70))
    _write_incident_report(
        incident_report_path,
        file_name="target.jpg",
        file_path=str(damaged_path),
    )
    incident_report = json.loads(incident_report_path.read_text(encoding="utf-8"))

    source_root = tmp_path / "source"
    _write_image(source_root / "target.jpg", size=(80, 90))

    source_index = index_source_roots([source_root])
    recovery_map = build_recovery_map(incident_report=incident_report, source_index=source_index)

    item = recovery_map["items"][0]
    candidate = item["source_candidates"][0]
    assert item["match_status"] == "unique_match"
    assert item["match_strategy"] == "exact_file_name"
    assert item["restore_safety"] == "safe"
    assert item["restore_reason"] == "same_width_taller_source"
    assert item["target_dimensions"] == {"width": 80, "height": 70}
    assert candidate["dimensions"] == {"width": 80, "height": 90}


def test_build_recovery_map_prefers_same_folder_candidate_for_ambiguous_name(tmp_path: Path) -> None:
    incident_report_path = tmp_path / "incident-report.json"
    damaged_path = tmp_path / "damaged" / "048.jpg"
    _write_image(damaged_path, size=(80, 70))
    _write_incident_report(
        incident_report_path,
        file_name="048.jpg",
        file_path=str(damaged_path),
    )
    incident_report = json.loads(incident_report_path.read_text(encoding="utf-8"))
    incident_report["folders"][0]["folder_name"] = "Target Folder"

    preferred_root = tmp_path / "preferred" / "Target Folder"
    other_root = tmp_path / "other" / "Elsewhere"
    _write_image(preferred_root / "048.jpg", size=(80, 90))
    _write_image(other_root / "048.jpg", size=(80, 90))

    source_index = index_source_roots([tmp_path / "preferred", tmp_path / "other"])
    recovery_map = build_recovery_map(incident_report=incident_report, source_index=source_index)

    item = recovery_map["items"][0]
    assert item["match_status"] == "unique_match"
    assert item["match_strategy"] == "folder_name_candidate"
    assert len(item["source_candidates"]) == 1
    assert Path(item["source_candidates"][0]["path"]).parent.name == "Target Folder"


def test_build_recovery_map_recovers_missing_by_folder_tail_token(tmp_path: Path) -> None:
    incident_report_path = tmp_path / "incident-report.json"
    damaged_path = tmp_path / "damaged" / "Target Folder 0042 1234567890.jpg"
    _write_image(damaged_path, size=(80, 70))
    _write_incident_report(
        incident_report_path,
        file_name=damaged_path.name,
        file_path=str(damaged_path),
    )
    incident_report = json.loads(incident_report_path.read_text(encoding="utf-8"))
    incident_report["folders"][0]["folder_name"] = "Target Folder"

    source_root = tmp_path / "source" / "Target Folder"
    _write_image(source_root / "0043-Target-Folder-0042-1234567890.jpg", size=(80, 90))

    source_index = index_source_roots([tmp_path / "source"])
    recovery_map = build_recovery_map(incident_report=incident_report, source_index=source_index)

    item = recovery_map["items"][0]
    assert item["match_status"] == "unique_match"
    assert item["match_strategy"] == "folder_tail_token"
    assert len(item["source_candidates"]) == 1
    assert item["restore_safety"] == "safe"
    assert item["restore_reason"] == "same_width_taller_source"


def test_restore_from_recovery_map_executes_copy_updates_metadata_and_backups(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    source_path = source_root / "target.jpg"
    _write_image(source_path, size=(80, 90))

    item_dir = tmp_path / "library" / "images" / "ITEM1.info"
    damaged_path = item_dir / "target.jpg"
    _write_image(damaged_path, size=(80, 70))
    (item_dir / "target_thumbnail.png").write_bytes(b"thumb")
    metadata_path = item_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps({"width": 80, "height": 70, "resolutionWidth": 80, "resolutionHeight": 70}),
        encoding="utf-8",
    )

    recovery_map_path = tmp_path / "recovery-map.json"
    recovery_map_path.write_text(
        json.dumps(
            {
                "summary": {"unique_matches": 1, "ambiguous_matches": 0, "missing_matches": 0},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "file_path": str(damaged_path),
                        "match_status": "unique_match",
                        "match_strategy": "exact_file_name",
                        "restore_safety": "safe",
                        "restore_reason": "same_width_taller_source",
                        "source_candidates": [{"path": str(source_path)}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = restore_from_recovery_map(
        recovery_map_path=recovery_map_path,
        execute=True,
        backup_root=tmp_path / "restore-backups",
    )

    assert result["restored"] == 1
    restored = cv2.imread(str(damaged_path))
    assert restored.shape[:2] == (90, 80)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["height"] == 90
    assert metadata["width"] == 80
    assert not (item_dir / "target_thumbnail.png").exists()
    backups = list((tmp_path / "restore-backups").rglob("*.jpg"))
    assert len(backups) == 1


def test_restore_from_recovery_map_skips_unsafe_unique_match_by_default(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    source_path = source_root / "target.jpg"
    _write_image(source_path, size=(80, 70))

    item_dir = tmp_path / "library" / "images" / "ITEM1.info"
    damaged_path = item_dir / "target.jpg"
    _write_image(damaged_path, size=(80, 60))

    recovery_map_path = tmp_path / "recovery-map.json"
    recovery_map_path.write_text(
        json.dumps(
            {
                "summary": {"unique_matches": 1, "ambiguous_matches": 0, "missing_matches": 0},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "file_path": str(damaged_path),
                        "match_status": "unique_match",
                        "match_strategy": "exact_file_name",
                        "restore_safety": "unsafe",
                        "restore_reason": "source_not_larger",
                        "source_candidates": [{"path": str(source_path)}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = restore_from_recovery_map(
        recovery_map_path=recovery_map_path,
        execute=True,
        backup_root=tmp_path / "restore-backups",
    )

    assert result["planned"] == 0
    assert result["restored"] == 0
    assert result["skipped"] == 1
    restored = cv2.imread(str(damaged_path))
    assert restored.shape[:2] == (60, 80)
    assert not (tmp_path / "restore-backups").exists()


def test_restore_from_recovery_map_deduplicates_same_target_path(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    source_path = source_root / "target.jpg"
    _write_image(source_path, size=(80, 90))

    item_dir = tmp_path / "library" / "images" / "ITEM1.info"
    damaged_path = item_dir / "target.jpg"
    _write_image(damaged_path, size=(80, 60))

    recovery_map_path = tmp_path / "recovery-map.json"
    recovery_map_path.write_text(
        json.dumps(
            {
                "summary": {"unique_matches": 2, "ambiguous_matches": 0, "missing_matches": 0},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "file_path": str(damaged_path),
                        "match_status": "unique_match",
                        "match_strategy": "exact_file_name",
                        "restore_safety": "safe",
                        "restore_reason": "same_width_taller_source",
                        "source_candidates": [{"path": str(source_path)}],
                    },
                    {
                        "item_id": "ITEM1",
                        "file_path": str(damaged_path),
                        "match_status": "unique_match",
                        "match_strategy": "exact_file_name",
                        "restore_safety": "safe",
                        "restore_reason": "same_width_taller_source",
                        "source_candidates": [{"path": str(source_path)}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    result = restore_from_recovery_map(
        recovery_map_path=recovery_map_path,
        execute=True,
        backup_root=tmp_path / "restore-backups",
    )

    assert result["planned"] == 1
    assert result["restored"] == 1
    assert result["skipped"] == 1
    statuses = [entry["status"] for entry in result["results"]]
    assert statuses == ["restored", "duplicate_target"]
    backups = [path for path in (tmp_path / "restore-backups").rglob("*") if path.is_file()]
    assert len(backups) == 1
    assert backups[0].name == "target.jpg"


def test_recovery_map_and_restore_commands_write_outputs(tmp_path: Path) -> None:
    incident_report_path = tmp_path / "incident-report.json"
    source_root = tmp_path / "source"
    damaged_dir = tmp_path / "damaged"
    _write_image(source_root / "target.jpg")
    _write_incident_report(
        incident_report_path,
        file_name="target.jpg",
        file_path=str(damaged_dir / "target.jpg"),
    )

    runner = CliRunner()
    source_index_path = tmp_path / "source-index.json"
    recovery_map_path = tmp_path / "recovery-map.json"

    index_result = runner.invoke(
        app,
        [
            "source-index",
            "--source-root",
            str(source_root),
            "--output-path",
            str(source_index_path),
        ],
    )
    assert index_result.exit_code == 0
    assert source_index_path.exists()

    map_result = runner.invoke(
        app,
        [
            "recovery-map",
            "--incident-report-path",
            str(incident_report_path),
            "--source-index-path",
            str(source_index_path),
            "--output-path",
            str(recovery_map_path),
        ],
    )
    assert map_result.exit_code == 0
    assert recovery_map_path.exists()

    restore_result = runner.invoke(
        app,
        [
            "restore-assets",
            "--recovery-map-path",
            str(recovery_map_path),
        ],
    )
    assert restore_result.exit_code == 0
