import json
from pathlib import Path

from typer.testing import CliRunner

from trackingface_vl.cli import app
from trackingface_vl.recovery_cases import build_recovery_cases


def test_build_recovery_cases_merges_local_and_network_maps() -> None:
    recovery_map = {
        "run_id": "recovery-map-1",
        "generated_at": "2026-04-14T05:10:00+08:00",
        "items": [
            {
                "item_id": "ITEM-LOCAL-SAFE",
                "file_path": "a.jpg",
                "match_status": "unique_match",
                "restore_safety": "safe",
                "restore_reason": "same_width_taller_source",
            },
            {
                "item_id": "ITEM-LOCAL-MISSING",
                "file_path": "b.jpg",
                "match_status": "missing",
                "restore_safety": "missing",
                "restore_reason": "missing_source",
            },
        ]
    }
    network_map = {
        "run_id": "network-map-1",
        "generated_at": "2026-04-14T05:20:00+08:00",
        "items": [
            {
                "item_id": "ITEM-NET-OK",
                "file_path": "c.jpg",
                "match_status": "resolved",
                "match_strategy": "network_tail_token",
                "candidate_url": "https://example.com/c.jpg",
            },
            {
                "item_id": "ITEM-NET-REVIEW",
                "file_path": "d.jpg",
                "match_status": "unresolved",
                "match_strategy": "network_unresolved",
                "candidate_url": "",
            },
        ]
    }

    payload = build_recovery_cases(recovery_map=recovery_map, network_recovery_map=network_map)

    assert payload["schema_version"]
    assert payload["run_id"]
    assert payload["generated_at"]
    assert payload["provenance"]["recovery_map_run_id"] == "recovery-map-1"
    assert payload["provenance"]["network_recovery_map_run_id"] == "network-map-1"
    assert payload["summary"]["total_cases"] == 4
    assert payload["summary"]["action_counts"]["restore_from_source"] == 1
    assert payload["summary"]["action_counts"]["try_network_recovery"] == 1
    assert payload["summary"]["action_counts"]["restore_from_network"] == 1
    assert payload["summary"]["action_counts"]["manual_review"] == 1
    by_item = {case["item_id"]: case for case in payload["cases"]}
    assert by_item["ITEM-LOCAL-SAFE"]["source"] == "local"
    assert by_item["ITEM-LOCAL-MISSING"]["recommended_action"] == "try_network_recovery"
    assert by_item["ITEM-LOCAL-MISSING"]["file_name"] == "b.jpg"
    assert by_item["ITEM-NET-OK"]["source"] == "network"
    assert by_item["ITEM-NET-REVIEW"]["recommended_action"] == "manual_review"


def test_recovery_cases_command_writes_combined_output(tmp_path: Path) -> None:
    recovery_map_path = tmp_path / "recovery-map.json"
    recovery_map_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "item_id": "ITEM-LOCAL-SAFE",
                        "file_path": "a.jpg",
                        "match_status": "unique_match",
                        "restore_safety": "safe",
                        "restore_reason": "same_width_taller_source",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    network_map_path = tmp_path / "network-recovery-map.json"
    network_map_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "item_id": "ITEM-NET-OK",
                        "file_path": "b.jpg",
                        "match_status": "resolved",
                        "match_strategy": "network_tail_token",
                        "candidate_url": "https://example.com/b.jpg",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "recovery-cases.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "recovery-cases",
            "--recovery-map-path",
            str(recovery_map_path),
            "--network-recovery-map-path",
            str(network_map_path),
            "--output-path",
            str(output_path),
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"]
    assert payload["run_id"]
    assert payload["summary"]["total_cases"] == 2
    assert payload["summary"]["action_counts"]["restore_from_source"] == 1
    assert payload["summary"]["action_counts"]["restore_from_network"] == 1


def test_build_recovery_cases_merges_local_and_network_state_for_same_item() -> None:
    recovery_map = {
        "items": [
            {
                "item_id": "ITEM-1",
                "item_name": "demo",
                "folder_name": "Folder A",
                "file_path": "a.jpg",
                "match_status": "missing",
                "restore_safety": "missing",
                "restore_reason": "missing_source",
            }
        ]
    }
    network_map = {
        "items": [
            {
                "item_id": "ITEM-1",
                "item_name": "demo",
                "folder_name": "Folder A",
                "file_path": "a.jpg",
                "match_status": "resolved",
                "match_strategy": "network_tail_token",
                "candidate_url": "https://example.com/a.jpg",
            }
        ]
    }

    payload = build_recovery_cases(recovery_map=recovery_map, network_recovery_map=network_map)

    assert payload["summary"]["total_cases"] == 1
    assert payload["summary"]["action_counts"]["restore_from_network"] == 1
    case = payload["cases"][0]
    assert case["item_id"] == "ITEM-1"
    assert case["local"]["status"] == "missing"
    assert case["network"]["status"] == "resolved"
    assert case["recommended_action"] == "restore_from_network"
    assert case["candidate_url"] == "https://example.com/a.jpg"
