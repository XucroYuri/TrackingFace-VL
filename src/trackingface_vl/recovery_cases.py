from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from trackingface_vl.artifact_metadata import build_artifact_metadata, compact_mapping


def build_recovery_cases(
    *,
    recovery_map: dict[str, object] | None = None,
    network_recovery_map: dict[str, object] | None = None,
) -> dict[str, object]:
    cases = _merge_cases(
        local_cases=_build_local_cases(recovery_map or {}),
        network_cases=_build_network_cases(network_recovery_map or {}),
    )
    action_counts = Counter(str(case.get("recommended_action") or "manual_review") for case in cases)
    source_counts = Counter(str(case.get("source") or "unknown") for case in cases)
    return {
        **build_artifact_metadata(
            prefix="recovery-cases",
            provenance=compact_mapping(
                {
                    "recovery_map_run_id": str((recovery_map or {}).get("run_id") or "") or None,
                    "recovery_map_generated_at": str((recovery_map or {}).get("generated_at") or "") or None,
                    "network_recovery_map_run_id": str((network_recovery_map or {}).get("run_id") or "") or None,
                    "network_recovery_map_generated_at": str((network_recovery_map or {}).get("generated_at") or "") or None,
                }
            ),
        ),
        "summary": {
            "total_cases": len(cases),
            "action_counts": dict(action_counts),
            "source_counts": dict(source_counts),
        },
        "cases": cases,
    }


def write_recovery_cases(
    *,
    output_path: Path,
    recovery_map_path: Path | None = None,
    network_recovery_map_path: Path | None = None,
) -> dict[str, object]:
    recovery_map = _load_json(recovery_map_path) if recovery_map_path else None
    network_recovery_map = _load_json(network_recovery_map_path) if network_recovery_map_path else None
    payload = build_recovery_cases(
        recovery_map=recovery_map,
        network_recovery_map=network_recovery_map,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _build_local_cases(recovery_map: dict[str, object]) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for item in recovery_map.get("items", []):
        if not isinstance(item, dict):
            continue
        match_status = str(item.get("match_status") or "")
        restore_safety = str(item.get("restore_safety") or "")
        if match_status == "unique_match" and restore_safety == "safe":
            action = "restore_from_source"
        elif match_status == "missing":
            action = "try_network_recovery"
        else:
            action = "manual_review"
        cases.append(
            {
                "item_id": str(item.get("item_id") or ""),
                "item_name": str(item.get("item_name") or ""),
                "folder_name": str(item.get("folder_name") or ""),
                "file_path": str(item.get("file_path") or ""),
                "file_name": Path(str(item.get("file_path") or "")).name,
                "source": "local",
                "status": match_status or "unknown",
                "recommended_action": action,
                "restore_safety": restore_safety or None,
                "reason": str(item.get("restore_reason") or item.get("match_strategy") or ""),
                "local": {
                    "status": match_status or "unknown",
                    "restore_safety": restore_safety or None,
                    "reason": str(item.get("restore_reason") or item.get("match_strategy") or ""),
                },
            }
        )
    return cases


def _build_network_cases(network_map: dict[str, object]) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for item in network_map.get("items", []):
        if not isinstance(item, dict):
            continue
        match_status = str(item.get("match_status") or "")
        if match_status == "resolved":
            action = "restore_from_network"
        else:
            action = "manual_review"
        cases.append(
            {
                "item_id": str(item.get("item_id") or ""),
                "item_name": str(item.get("item_name") or ""),
                "folder_name": str(item.get("folder_name") or ""),
                "file_path": str(item.get("file_path") or ""),
                "file_name": str(item.get("file_name") or Path(str(item.get("file_path") or "")).name),
                "source": "network",
                "status": match_status or "unknown",
                "recommended_action": action,
                "restore_safety": None,
                "reason": str(item.get("match_strategy") or ""),
                "candidate_url": str(item.get("candidate_url") or ""),
                "network": {
                    "status": match_status or "unknown",
                    "reason": str(item.get("match_strategy") or ""),
                    "candidate_url": str(item.get("candidate_url") or ""),
                },
            }
        )
    return cases


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _merge_cases(
    *,
    local_cases: list[dict[str, object]],
    network_cases: list[dict[str, object]],
) -> list[dict[str, object]]:
    merged: dict[str, dict[str, object]] = {}
    for case in [*local_cases, *network_cases]:
        key = _case_key(case)
        existing = merged.get(key)
        if existing is None:
            merged[key] = {
                "item_id": str(case.get("item_id") or ""),
                "item_name": str(case.get("item_name") or ""),
                "folder_name": str(case.get("folder_name") or ""),
                "file_path": str(case.get("file_path") or ""),
                "file_name": str(case.get("file_name") or ""),
                "local": None,
                "network": None,
            }
            existing = merged[key]
        if case.get("local"):
            existing["local"] = dict(case["local"]) if isinstance(case["local"], dict) else case["local"]
        if case.get("network"):
            existing["network"] = dict(case["network"]) if isinstance(case["network"], dict) else case["network"]

    return [_finalize_case(case) for case in merged.values()]


def _case_key(case: dict[str, object]) -> str:
    item_id = str(case.get("item_id") or "")
    if item_id:
        return item_id
    return str(case.get("file_path") or "")


def _finalize_case(case: dict[str, object]) -> dict[str, object]:
    local = case.get("local") if isinstance(case.get("local"), dict) else None
    network = case.get("network") if isinstance(case.get("network"), dict) else None

    recommended_action = "manual_review"
    if local and str(local.get("status") or "") == "unique_match" and str(local.get("restore_safety") or "") == "safe":
        recommended_action = "restore_from_source"
    elif network and str(network.get("status") or "") == "resolved":
        recommended_action = "restore_from_network"
    elif local and str(local.get("status") or "") == "missing":
        recommended_action = "try_network_recovery"

    source = "local"
    if local and network:
        source = "local+network"
    elif network and not local:
        source = "network"

    reason = ""
    candidate_url = ""
    status = "unknown"
    if recommended_action == "restore_from_source" and local:
        reason = str(local.get("reason") or "")
        status = str(local.get("status") or "unknown")
    elif recommended_action == "restore_from_network" and network:
        reason = str(network.get("reason") or "")
        candidate_url = str(network.get("candidate_url") or "")
        status = str(network.get("status") or "unknown")
    elif recommended_action == "try_network_recovery" and local:
        reason = str(local.get("reason") or "")
        status = str(local.get("status") or "unknown")
    else:
        reason = str((network or local or {}).get("reason") or "")
        candidate_url = str((network or {}).get("candidate_url") or "")
        status = str((network or local or {}).get("status") or "unknown")

    return {
        **case,
        "source": source,
        "status": status,
        "recommended_action": recommended_action,
        "restore_safety": str(local.get("restore_safety") or "") or None if local else None,
        "reason": reason,
        "candidate_url": candidate_url,
    }
