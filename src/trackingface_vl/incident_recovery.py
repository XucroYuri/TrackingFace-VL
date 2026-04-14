from __future__ import annotations

import copy
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from trackingface_vl.artifact_metadata import build_artifact_metadata, compact_mapping
from trackingface_vl.tree_processor import load_tree_state, save_tree_state


COMPLETED_STATUSES = {"completed", "completed_safe", "affected_completed"}
PENDING_STATUSES = {"pending", "pending_safe", "running"}


def build_incident_report(*, run_root: Path, state_path: Path | None = None) -> dict[str, Any]:
    state = load_tree_state(state_path) if state_path else {"folders": {}}
    folder_state = state.get("folders", {}) if isinstance(state.get("folders"), dict) else {}
    affected_folders: list[dict[str, Any]] = []
    crop_items = 0
    manifest_folders = 0
    manifest_run_ids: set[str] = set()
    manifest_schema_versions: set[str] = set()

    manifests_root = run_root / "folders"
    for manifest_path in sorted(manifests_root.glob("*/latest.json")):
        manifest_folders += 1
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_run_id = str(payload.get("run_id") or "")
        manifest_schema_version = str(payload.get("schema_version") or "")
        if manifest_run_id:
            manifest_run_ids.add(manifest_run_id)
        if manifest_schema_version:
            manifest_schema_versions.add(manifest_schema_version)
        folder_id = manifest_path.parent.name
        state_entry = folder_state.get(folder_id, {}) if isinstance(folder_state, dict) else {}
        folder_name = str(state_entry.get("folder_name") or folder_id)
        incidents: list[dict[str, Any]] = []

        for item in payload.get("items", []):
            if not isinstance(item, dict):
                continue
            watermark = item.get("watermark", {})
            if not isinstance(watermark, dict) or watermark.get("status") != "crop":
                continue
            crop_items += 1
            incident_types = _classify_crop_incident(watermark.get("crop_bounds"))
            if not incident_types:
                continue
            incidents.append(
                {
                    "item_id": str(item.get("item_id") or ""),
                    "item_name": str(item.get("item_name") or ""),
                    "file_path": str(item.get("file_path") or ""),
                    "decision": str(item.get("decision") or ""),
                    "target_folder": str(item.get("target_folder") or ""),
                    "crop_bounds": dict(watermark.get("crop_bounds") or {}),
                    "incident_types": incident_types,
                    "note": _incident_note(incident_types),
                }
            )

        if not incidents:
            continue

        affected_folders.append(
            {
                "folder_id": folder_id,
                "folder_name": folder_name,
                "manifest_path": str(manifest_path),
                "state_status": str(state_entry.get("status") or "unknown"),
                "incident_count": len(incidents),
                "incidents": incidents,
            }
        )

    status_counts = _count_state_statuses(folder_state)
    safe_completed_folders = max(0, status_counts["completed_like"] - len(affected_folders))
    metadata = build_artifact_metadata(
        prefix="incident-report",
        provenance=compact_mapping(
            {
                "source_manifest_run_ids": sorted(manifest_run_ids),
                "source_manifest_schema_versions": sorted(manifest_schema_versions),
                "root_folder_id": str(state.get("root_folder_id") or "") or None,
            }
        ),
    )
    return {
        **metadata,
        "run_root": str(run_root),
        "state_path": str(state_path) if state_path else None,
        "summary": {
            "manifest_folders": manifest_folders,
            "crop_items": crop_items,
            "affected_folders": len(affected_folders),
            "affected_items": sum(folder["incident_count"] for folder in affected_folders),
            "completed_folders": status_counts["completed_like"],
            "safe_completed_folders": safe_completed_folders,
            "pending_folders": status_counts["pending_like"],
            "failed_folders": status_counts["failed"],
        },
        "folders": affected_folders,
    }


def rewrite_tree_state_for_recovery(state: dict[str, Any], incident_report: dict[str, Any]) -> dict[str, Any]:
    rewritten = copy.deepcopy(state)
    folder_entries = rewritten.get("folders", {})
    if not isinstance(folder_entries, dict):
        return rewritten

    affected_counts = {
        str(folder.get("folder_id") or ""): int(folder.get("incident_count") or len(folder.get("incidents", [])))
        for folder in incident_report.get("folders", [])
        if isinstance(folder, dict)
    }

    for folder_id, entry in folder_entries.items():
        if not isinstance(entry, dict):
            continue
        status = str(entry.get("status") or "")
        if folder_id in affected_counts:
            entry["status"] = "affected_completed"
            entry["recovery_status"] = "restore_required"
            entry["incident_count"] = affected_counts[folder_id]
            continue
        if status in {"affected_completed"}:
            entry["recovery_status"] = "restore_required"
            continue
        if status in PENDING_STATUSES:
            entry["status"] = "pending_safe"
            entry["recovery_status"] = "safe_to_resume"
            continue
        if status in {"completed", "completed_safe"}:
            entry["status"] = "completed_safe"
            entry["recovery_status"] = "verified_safe"
            entry.pop("incident_count", None)
            continue
    return rewritten


def build_recovery_queue(
    *,
    incident_report: dict[str, Any],
    state: dict[str, Any],
    rewrite_state: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    rewritten_state = rewrite_tree_state_for_recovery(state, incident_report) if rewrite_state else None
    active_state = rewritten_state or state
    folder_entries = active_state.get("folders", {}) if isinstance(active_state.get("folders"), dict) else {}

    folder_actions: list[dict[str, Any]] = []
    item_actions: list[dict[str, Any]] = []
    for folder in incident_report.get("folders", []):
        if not isinstance(folder, dict):
            continue
        folder_id = str(folder.get("folder_id") or "")
        incidents = [incident for incident in folder.get("incidents", []) if isinstance(incident, dict)]
        folder_actions.append(
            {
                "folder_id": folder_id,
                "folder_name": str(folder.get("folder_name") or folder_id),
                "manifest_path": str(folder.get("manifest_path") or ""),
                "current_status": str((state.get("folders", {}) if isinstance(state.get("folders"), dict) else {}).get(folder_id, {}).get("status") or "unknown"),
                "next_status": str(folder_entries.get(folder_id, {}).get("status") or ""),
                "affected_item_count": len(incidents),
                "recommended_action": "restore_original_assets_then_reanalyze",
            }
        )
        for incident in incidents:
            item_actions.append(
                {
                    "folder_id": folder_id,
                    "folder_name": str(folder.get("folder_name") or folder_id),
                    "item_id": str(incident.get("item_id") or ""),
                    "item_name": str(incident.get("item_name") or ""),
                    "file_path": str(incident.get("file_path") or ""),
                    "incident_types": list(incident.get("incident_types") or []),
                    "recommended_action": "restore_original_asset",
                }
            )

    pending_resume_folders = [
        {
            "folder_id": folder_id,
            "folder_name": str(entry.get("folder_name") or folder_id),
            "status": str(entry.get("status") or ""),
        }
        for folder_id, entry in folder_entries.items()
        if isinstance(entry, dict) and str(entry.get("status") or "") == "pending_safe"
    ]

    completed_safe_folders = [
        folder_id
        for folder_id, entry in folder_entries.items()
        if isinstance(entry, dict) and str(entry.get("status") or "") == "completed_safe"
    ]

    queue = {
        **build_artifact_metadata(
            prefix="recovery-queue",
            provenance=compact_mapping(
                {
                    "incident_report_run_id": str(incident_report.get("run_id") or "") or None,
                    "incident_report_generated_at": str(incident_report.get("generated_at") or "") or None,
                    "incident_report_schema_version": str(incident_report.get("schema_version") or "") or None,
                }
            ),
        ),
        "run_root": str(incident_report.get("run_root") or ""),
        "summary": {
            "affected_completed_folders": len(folder_actions),
            "affected_items": len(item_actions),
            "pending_safe_folders": len(pending_resume_folders),
            "completed_safe_folders": len(completed_safe_folders),
        },
        "folder_actions": folder_actions,
        "pending_resume_folders": pending_resume_folders,
        "item_actions": item_actions,
    }
    return queue, rewritten_state


def reopen_recovery_state(
    *,
    state: dict[str, Any],
    folder_ids: list[str] | None = None,
    all_affected: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rewritten = copy.deepcopy(state)
    folder_entries = rewritten.get("folders", {})
    if not isinstance(folder_entries, dict):
        folder_entries = {}
        rewritten["folders"] = folder_entries

    requested_ids = _select_reopen_targets(
        folder_entries=folder_entries,
        folder_ids=folder_ids,
        all_affected=all_affected,
    )
    reopened_folders: list[dict[str, Any]] = []
    skipped_folders: list[dict[str, Any]] = []

    for folder_id in requested_ids:
        entry = folder_entries.get(folder_id)
        if not isinstance(entry, dict):
            skipped_folders.append(
                {
                    "folder_id": folder_id,
                    "reason": "missing_folder",
                }
            )
            continue

        previous_status = str(entry.get("status") or "")
        if previous_status != "affected_completed":
            skipped_folders.append(
                {
                    "folder_id": folder_id,
                    "folder_name": str(entry.get("folder_name") or folder_id),
                    "reason": f"status_not_reopenable:{previous_status or 'unknown'}",
                }
            )
            continue

        entry["status"] = "pending_safe"
        entry["manifest_path"] = None
        entry["error"] = None
        entry["recovery_status"] = "restored_pending_reanalysis"
        entry.pop("incident_count", None)
        reopened_folders.append(
            {
                "folder_id": folder_id,
                "folder_name": str(entry.get("folder_name") or folder_id),
                "previous_status": previous_status,
                "next_status": "pending_safe",
            }
        )

    payload = {
        **build_artifact_metadata(
            prefix="reopen-recovery",
            provenance=compact_mapping(
                {
                    "root_folder_id": str(state.get("root_folder_id") or "") or None,
                }
            ),
        ),
        "summary": {
            "requested_folders": len(requested_ids),
            "reopened_folders": len(reopened_folders),
            "skipped_folders": len(skipped_folders),
        },
        "reopened_folders": reopened_folders,
        "skipped_folders": skipped_folders,
    }
    return payload, rewritten


def write_reopen_recovery_state(
    *,
    state_path: Path,
    output_path: Path,
    folder_ids: list[str] | None = None,
    all_affected: bool = False,
) -> dict[str, Any]:
    if not state_path.exists():
        raise ValueError(f"State file not found: {state_path}")
    if state_path.resolve() == output_path.resolve():
        raise ValueError("--output-path must differ from --state-path for reopen-recovery")
    state = load_tree_state(state_path)
    payload, rewritten_state = reopen_recovery_state(
        state=state,
        folder_ids=folder_ids,
        all_affected=all_affected,
    )
    backup_path = state_path.parent / f"{state_path.stem}.pre-reopen-{_timestamp_for_filename()}{state_path.suffix}"
    shutil.copyfile(state_path, backup_path)
    save_tree_state(state_path, rewritten_state)
    payload["state_path"] = str(state_path)
    payload["state_backup_path"] = str(backup_path)
    _write_json(output_path, payload)
    return payload


def write_incident_report(*, run_root: Path, state_path: Path | None, output_path: Path) -> dict[str, Any]:
    report = build_incident_report(run_root=run_root, state_path=state_path)
    _write_json(output_path, report)
    return report


def write_recovery_queue(
    *,
    incident_report_path: Path,
    state_path: Path,
    output_path: Path,
    rewrite_state: bool = False,
) -> dict[str, Any]:
    incident_report = json.loads(incident_report_path.read_text(encoding="utf-8"))
    state = load_tree_state(state_path)
    queue, rewritten_state = build_recovery_queue(
        incident_report=incident_report,
        state=state,
        rewrite_state=rewrite_state,
    )
    if rewrite_state and rewritten_state is not None and state_path.exists():
        backup_path = state_path.parent / f"{state_path.stem}.pre-recovery-{_timestamp_for_filename()}{state_path.suffix}"
        shutil.copyfile(state_path, backup_path)
        save_tree_state(state_path, rewritten_state)
        queue["state_backup_path"] = str(backup_path)
        queue["state_path"] = str(state_path)
    _write_json(output_path, queue)
    return queue


def _select_reopen_targets(
    *,
    folder_entries: dict[str, Any],
    folder_ids: list[str] | None,
    all_affected: bool,
) -> list[str]:
    requested_ids = [folder_id for folder_id in folder_ids or [] if folder_id]
    if requested_ids:
        return requested_ids
    if all_affected:
        return [
            folder_id
            for folder_id, entry in folder_entries.items()
            if isinstance(entry, dict) and str(entry.get("status") or "") == "affected_completed"
        ]
    return []


def _classify_crop_incident(crop_bounds: Any) -> list[str]:
    if not isinstance(crop_bounds, dict):
        return []
    try:
        top_crop = int(crop_bounds.get("y1", 0))
    except (TypeError, ValueError):
        return []
    if top_crop > 0:
        return ["top_edge_removed"]
    return []


def _incident_note(incident_types: list[str]) -> str:
    if "top_edge_removed" in incident_types:
        return "top-edge crop removes subject area and violates the edge-only watermark policy"
    return "crop incident requires manual recovery review"


def _count_state_statuses(folders: Any) -> dict[str, int]:
    counts = {"completed_like": 0, "pending_like": 0, "failed": 0}
    if not isinstance(folders, dict):
        return counts
    for entry in folders.values():
        if not isinstance(entry, dict):
            continue
        status = str(entry.get("status") or "")
        if status in COMPLETED_STATUSES:
            counts["completed_like"] += 1
        elif status in PENDING_STATUSES:
            counts["pending_like"] += 1
        elif status == "failed":
            counts["failed"] += 1
    return counts


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _timestamp_for_filename() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
