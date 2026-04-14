from __future__ import annotations

from collections import Counter
from typing import Any

from trackingface_vl.artifact_metadata import build_artifact_metadata, compact_mapping


def build_eval_report(*, manifest: dict[str, object]) -> dict[str, object]:
    items = [item for item in manifest.get("items", []) if isinstance(item, dict)]
    decisions = Counter(str(item.get("decision") or "unassigned") for item in items)
    warning_count = sum(len(_warnings_for_item(item)) for item in items)
    analysis_error_count = sum(1 for item in items if item.get("analysis_error"))

    runtime: dict[str, object] = {}
    config = manifest.get("config")
    if isinstance(config, dict):
        runtime_payload = config.get("runtime")
        if isinstance(runtime_payload, dict):
            runtime = dict(runtime_payload)

    return {
        **build_artifact_metadata(
            prefix="eval-report",
            provenance=compact_mapping(
                {
                    "source_manifest_run_id": str(manifest.get("run_id") or "") or None,
                    "source_manifest_generated_at": str(manifest.get("generated_at") or "") or None,
                    "source_manifest_schema_version": str(manifest.get("schema_version") or "") or None,
                }
            ),
        ),
        "summary": {
            "total_items": len(items),
            "decision_counts": dict(decisions),
            "warning_count": warning_count,
            "analysis_error_count": analysis_error_count,
        },
        "runtime": runtime,
        "manifest_summary": manifest.get("summary") if isinstance(manifest.get("summary"), dict) else {},
    }


def build_run_diff(*, baseline: dict[str, object], candidate: dict[str, object]) -> dict[str, object]:
    baseline_items = _index_items(baseline)
    candidate_items = _index_items(candidate)

    baseline_ids = set(baseline_items)
    candidate_ids = set(candidate_items)

    added_item_ids = sorted(candidate_ids - baseline_ids)
    removed_item_ids = sorted(baseline_ids - candidate_ids)

    changed_decisions: list[dict[str, object]] = []
    changed_warnings: list[dict[str, object]] = []
    changed_errors: list[dict[str, object]] = []
    unchanged_count = 0

    for item_id in sorted(baseline_ids & candidate_ids):
        baseline_item = baseline_items[item_id]
        candidate_item = candidate_items[item_id]
        baseline_decision = str(baseline_item.get("decision") or "")
        candidate_decision = str(candidate_item.get("decision") or "")
        baseline_warnings = _warnings_for_item(baseline_item)
        candidate_warnings = _warnings_for_item(candidate_item)
        baseline_error = str(baseline_item.get("analysis_error") or "")
        candidate_error = str(candidate_item.get("analysis_error") or "")

        changed = False
        if baseline_decision != candidate_decision:
            changed = True
            changed_decisions.append(
                {
                    "item_id": item_id,
                    "baseline_decision": baseline_decision,
                    "candidate_decision": candidate_decision,
                }
            )
        if baseline_warnings != candidate_warnings:
            changed = True
            changed_warnings.append(
                {
                    "item_id": item_id,
                    "baseline_warnings": baseline_warnings,
                    "candidate_warnings": candidate_warnings,
                }
            )
        if baseline_error != candidate_error:
            changed = True
            changed_errors.append(
                {
                    "item_id": item_id,
                    "baseline_error": baseline_error,
                    "candidate_error": candidate_error,
                }
            )
        if not changed:
            unchanged_count += 1

    return {
        **build_artifact_metadata(
            prefix="run-diff",
            provenance=compact_mapping(
                {
                    "baseline_run_id": str(baseline.get("run_id") or "") or None,
                    "baseline_generated_at": str(baseline.get("generated_at") or "") or None,
                    "baseline_schema_version": str(baseline.get("schema_version") or "") or None,
                    "candidate_run_id": str(candidate.get("run_id") or "") or None,
                    "candidate_generated_at": str(candidate.get("generated_at") or "") or None,
                    "candidate_schema_version": str(candidate.get("schema_version") or "") or None,
                }
            ),
        ),
        "baseline_run_id": str(baseline.get("run_id") or "") or None,
        "baseline_generated_at": str(baseline.get("generated_at") or "") or None,
        "candidate_run_id": str(candidate.get("run_id") or "") or None,
        "candidate_generated_at": str(candidate.get("generated_at") or "") or None,
        "summary": {
            "added_item_ids": added_item_ids,
            "removed_item_ids": removed_item_ids,
            "changed_decisions": changed_decisions,
            "changed_warnings": changed_warnings,
            "changed_errors": changed_errors,
            "unchanged_count": unchanged_count,
        },
        "baseline_summary": baseline.get("summary") if isinstance(baseline.get("summary"), dict) else {},
        "candidate_summary": candidate.get("summary") if isinstance(candidate.get("summary"), dict) else {},
    }


def _index_items(payload: dict[str, object]) -> dict[str, dict[str, Any]]:
    items: dict[str, dict[str, Any]] = {}
    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("item_id") or "")
        if item_id:
            items[item_id] = item
    return items


def _warnings_for_item(item: dict[str, Any]) -> list[str]:
    return [str(value) for value in item.get("warnings", []) if isinstance(value, str)]
