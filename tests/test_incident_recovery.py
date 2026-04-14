import json
from pathlib import Path

from typer.testing import CliRunner

from trackingface_vl.cli import app
from trackingface_vl.config import AppConfig
from trackingface_vl.incident_recovery import (
    build_incident_report,
    build_recovery_queue,
    reopen_recovery_state,
    rewrite_tree_state_for_recovery,
)
from trackingface_vl.tree_processor import load_tree_state, process_tree, save_tree_state


def _write_manifest(path: Path, *, items: list[dict], summary: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": f"run-{path.parent.name.lower()}",
                "generated_at": "2026-04-14T04:30:00+08:00",
                "config": {"root_folder_id": "ROOT"},
                "summary": summary or {"total": len(items)},
                "items": items,
            },
        ),
        encoding="utf-8",
    )


def test_build_incident_report_detects_top_edge_crop_incidents(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    state_path = run_root / "state.json"
    save_tree_state(
        state_path,
        {
            "root_folder_id": "ROOT",
            "folders": {
                "A": {
                    "folder_id": "A",
                    "folder_name": "Folder A",
                    "parent_folder_id": "ROOT",
                    "item_count": 2,
                    "status": "completed",
                    "manifest_path": str(run_root / "folders" / "A" / "latest.json"),
                    "error": None,
                },
                "B": {
                    "folder_id": "B",
                    "folder_name": "Folder B",
                    "parent_folder_id": "ROOT",
                    "item_count": 1,
                    "status": "pending",
                    "manifest_path": None,
                    "error": None,
                },
            },
        },
    )
    _write_manifest(
        run_root / "folders" / "A" / "latest.json",
        items=[
            {
                "item_id": "ITEM-TOP",
                "item_name": "bad",
                "file_path": "bad.jpg",
                "watermark": {"status": "crop", "crop_bounds": {"x1": 0, "y1": 18, "x2": 100, "y2": 100}},
                "decision": "archive_no_visible_face",
                "target_folder": "No Visible Face",
            },
            {
                "item_id": "ITEM-BOTTOM",
                "item_name": "safe",
                "file_path": "safe.jpg",
                "watermark": {"status": "crop", "crop_bounds": {"x1": 0, "y1": 0, "x2": 100, "y2": 90}},
                "decision": "keep_clear_face",
                "target_folder": "Clear Face",
            },
        ],
    )

    report = build_incident_report(run_root=run_root, state_path=state_path)

    assert report["schema_version"]
    assert report["run_id"]
    assert report["generated_at"]
    assert report["provenance"]["source_manifest_run_ids"] == ["run-a"]
    assert report["provenance"]["source_manifest_schema_versions"] == ["2.0"]
    assert report["summary"]["manifest_folders"] == 1
    assert report["summary"]["crop_items"] == 2
    assert report["summary"]["affected_folders"] == 1
    assert report["summary"]["affected_items"] == 1
    assert report["summary"]["pending_folders"] == 1
    assert report["folders"][0]["folder_id"] == "A"
    assert report["folders"][0]["state_status"] == "completed"
    assert report["folders"][0]["incidents"][0]["item_id"] == "ITEM-TOP"
    assert report["folders"][0]["incidents"][0]["incident_types"] == ["top_edge_removed"]


def test_build_recovery_queue_can_rewrite_tree_state(tmp_path: Path) -> None:
    state = {
        "root_folder_id": "ROOT",
        "folders": {
            "A": {"folder_id": "A", "folder_name": "Folder A", "parent_folder_id": "ROOT", "item_count": 2, "status": "completed", "manifest_path": "a.json", "error": None},
            "B": {"folder_id": "B", "folder_name": "Folder B", "parent_folder_id": "ROOT", "item_count": 3, "status": "pending", "manifest_path": None, "error": None},
            "C": {"folder_id": "C", "folder_name": "Folder C", "parent_folder_id": "ROOT", "item_count": 1, "status": "completed", "manifest_path": "c.json", "error": None},
            "D": {"folder_id": "D", "folder_name": "Folder D", "parent_folder_id": "ROOT", "item_count": 1, "status": "failed", "manifest_path": None, "error": "boom"},
        },
    }
    report = {
        "schema_version": "1.0",
        "run_id": "incident-report-123",
        "generated_at": "2026-04-14T05:00:00+08:00",
        "run_root": str(tmp_path / "run"),
        "summary": {"affected_folders": 1, "affected_items": 2},
        "folders": [
            {
                "folder_id": "A",
                "folder_name": "Folder A",
                "manifest_path": "a.json",
                "state_status": "completed",
                "incidents": [
                    {"item_id": "ITEM-1", "incident_types": ["top_edge_removed"]},
                    {"item_id": "ITEM-2", "incident_types": ["top_edge_removed"]},
                ],
            }
        ],
    }

    queue, rewritten = build_recovery_queue(incident_report=report, state=state, rewrite_state=True)

    assert queue["schema_version"]
    assert queue["run_id"]
    assert queue["generated_at"]
    assert queue["provenance"]["incident_report_run_id"] == "incident-report-123"
    assert queue["provenance"]["incident_report_generated_at"] == "2026-04-14T05:00:00+08:00"
    assert queue["summary"]["affected_completed_folders"] == 1
    assert queue["summary"]["pending_safe_folders"] == 1
    assert queue["summary"]["completed_safe_folders"] == 1
    assert queue["folder_actions"][0]["folder_id"] == "A"
    assert queue["folder_actions"][0]["recommended_action"] == "restore_original_assets_then_reanalyze"
    assert rewritten["folders"]["A"]["status"] == "affected_completed"
    assert rewritten["folders"]["A"]["recovery_status"] == "restore_required"
    assert rewritten["folders"]["A"]["incident_count"] == 2
    assert rewritten["folders"]["B"]["status"] == "pending_safe"
    assert rewritten["folders"]["C"]["status"] == "completed_safe"
    assert rewritten["folders"]["D"]["status"] == "failed"


def test_process_tree_skips_affected_completed_and_runs_pending_safe(tmp_path: Path) -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {"id": "A", "name": "Folder A", "children": []},
                {"id": "B", "name": "Folder B", "children": []},
            ],
        }
    ]
    save_tree_state(
        tmp_path / "state.json",
        {
            "root_folder_id": "ROOT",
            "folders": {
                "A": {"folder_id": "A", "folder_name": "Folder A", "parent_folder_id": "ROOT", "item_count": 1, "status": "affected_completed", "manifest_path": "a.json", "error": None},
                "B": {"folder_id": "B", "folder_name": "Folder B", "parent_folder_id": "ROOT", "item_count": 1, "status": "pending_safe", "manifest_path": None, "error": None},
            },
        },
    )
    analyze_calls: list[str] = []

    class DummyEagleClient:
        def list_folders(self) -> list[dict]:
            return folder_tree

        def count_items(self, folder_id: str) -> int:
            return 1

    def fake_analyze(*, config: AppConfig, output_root: Path, root_folder_id: str | None = None, limit: int | None = None) -> Path:
        analyze_calls.append(str(root_folder_id))
        manifest_path = output_root / "latest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"summary": {"total": 1}}), encoding="utf-8")
        return manifest_path

    process_tree(
        config=AppConfig(),
        root_folder_id="ROOT",
        output_root=tmp_path,
        eagle_client=DummyEagleClient(),
        analyze_fn=fake_analyze,
        apply_fn=lambda **_: {"total": 1},
        health_check=lambda: None,
    )

    assert analyze_calls == ["B"]
    state = load_tree_state(tmp_path / "state.json")
    assert state["folders"]["A"]["status"] == "affected_completed"
    assert state["folders"]["B"]["status"] == "completed"


def test_reopen_recovery_state_requeues_affected_completed_folders() -> None:
    state = {
        "root_folder_id": "ROOT",
        "folders": {
            "A": {
                "folder_id": "A",
                "folder_name": "Folder A",
                "parent_folder_id": "ROOT",
                "item_count": 2,
                "status": "affected_completed",
                "manifest_path": "a.json",
                "error": None,
                "incident_count": 2,
                "recovery_status": "restore_required",
            },
            "B": {
                "folder_id": "B",
                "folder_name": "Folder B",
                "parent_folder_id": "ROOT",
                "item_count": 1,
                "status": "completed_safe",
                "manifest_path": "b.json",
                "error": None,
                "recovery_status": "verified_safe",
            },
        },
    }

    payload, rewritten = reopen_recovery_state(state=state, all_affected=True)

    assert payload["schema_version"]
    assert payload["run_id"]
    assert payload["generated_at"]
    assert payload["summary"]["requested_folders"] == 1
    assert payload["summary"]["reopened_folders"] == 1
    assert payload["summary"]["skipped_folders"] == 0
    assert payload["reopened_folders"][0]["folder_id"] == "A"
    assert payload["reopened_folders"][0]["previous_status"] == "affected_completed"
    assert rewritten["folders"]["A"]["status"] == "pending_safe"
    assert rewritten["folders"]["A"]["manifest_path"] is None
    assert rewritten["folders"]["A"]["recovery_status"] == "restored_pending_reanalysis"
    assert "incident_count" not in rewritten["folders"]["A"]
    assert rewritten["folders"]["B"]["status"] == "completed_safe"


def test_incident_report_and_recovery_queue_commands_write_outputs(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    state_path = run_root / "state.json"
    save_tree_state(
        state_path,
        {
            "root_folder_id": "ROOT",
            "folders": {
                "A": {
                    "folder_id": "A",
                    "folder_name": "Folder A",
                    "parent_folder_id": "ROOT",
                    "item_count": 1,
                    "status": "completed",
                    "manifest_path": str(run_root / "folders" / "A" / "latest.json"),
                    "error": None,
                }
            },
        },
    )
    _write_manifest(
        run_root / "folders" / "A" / "latest.json",
        items=[
            {
                "item_id": "ITEM-TOP",
                "item_name": "bad",
                "file_path": "bad.jpg",
                "watermark": {"status": "crop", "crop_bounds": {"x1": 0, "y1": 12, "x2": 100, "y2": 100}},
                "decision": "archive_no_visible_face",
                "target_folder": "No Visible Face",
            }
        ],
    )

    runner = CliRunner()
    report_path = run_root / "incident-report.json"
    queue_path = run_root / "recovery-queue.json"

    report_result = runner.invoke(
        app,
        [
            "incident-report",
            "--run-root",
            str(run_root),
            "--state-path",
            str(state_path),
            "--output-path",
            str(report_path),
        ],
    )
    assert report_result.exit_code == 0
    assert report_path.exists()
    report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_payload["schema_version"]
    assert report_payload["run_id"]

    queue_result = runner.invoke(
        app,
        [
            "recovery-queue",
            "--incident-report-path",
            str(report_path),
            "--state-path",
            str(state_path),
            "--output-path",
            str(queue_path),
            "--rewrite-state",
        ],
    )
    assert queue_result.exit_code == 0
    assert queue_path.exists()
    queue_payload = json.loads(queue_path.read_text(encoding="utf-8"))
    assert queue_payload["schema_version"]
    assert queue_payload["run_id"]
    assert queue_payload["provenance"]["incident_report_run_id"] == report_payload["run_id"]
    rewritten = load_tree_state(state_path)
    assert rewritten["folders"]["A"]["status"] == "affected_completed"


def test_reopen_recovery_command_rewrites_state_and_writes_artifact(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    save_tree_state(
        state_path,
        {
            "root_folder_id": "ROOT",
            "folders": {
                "A": {
                    "folder_id": "A",
                    "folder_name": "Folder A",
                    "parent_folder_id": "ROOT",
                    "item_count": 1,
                    "status": "affected_completed",
                    "manifest_path": "a.json",
                    "error": None,
                    "incident_count": 1,
                    "recovery_status": "restore_required",
                }
            },
        },
    )

    runner = CliRunner()
    output_path = tmp_path / "reopen-recovery.json"
    result = runner.invoke(
        app,
        [
            "reopen-recovery",
            "--state-path",
            str(state_path),
            "--all-affected",
            "--output-path",
            str(output_path),
        ],
    )

    assert result.exit_code == 0
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"]
    assert payload["run_id"]
    assert payload["summary"]["reopened_folders"] == 1
    assert Path(payload["state_backup_path"]).exists()
    rewritten = load_tree_state(state_path)
    assert rewritten["folders"]["A"]["status"] == "pending_safe"


def test_reopen_recovery_command_rejects_output_path_equal_to_state_path(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    save_tree_state(
        state_path,
        {
            "root_folder_id": "ROOT",
            "folders": {
                "A": {
                    "folder_id": "A",
                    "folder_name": "Folder A",
                    "parent_folder_id": "ROOT",
                    "item_count": 1,
                    "status": "affected_completed",
                    "manifest_path": "a.json",
                    "error": None,
                    "incident_count": 1,
                    "recovery_status": "restore_required",
                }
            },
        },
    )
    original_text = state_path.read_text(encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "reopen-recovery",
            "--state-path",
            str(state_path),
            "--all-affected",
            "--output-path",
            str(state_path),
        ],
    )

    assert result.exit_code != 0
    assert "must differ" in result.stdout
    assert state_path.read_text(encoding="utf-8") == original_text


def test_reopen_recovery_command_handles_missing_state_path(tmp_path: Path) -> None:
    state_path = tmp_path / "missing-state.json"
    output_path = tmp_path / "reopen-recovery.json"

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "reopen-recovery",
            "--state-path",
            str(state_path),
            "--all-affected",
            "--output-path",
            str(output_path),
        ],
    )

    assert result.exit_code != 0
    assert "State file not found" in result.stdout
    assert not output_path.exists()
