from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from trackingface_vl.artifact_metadata import build_artifact_metadata, compact_mapping


def build_review_queue(*, manifest: dict[str, object]) -> dict[str, object]:
    items: list[dict[str, object]] = []
    reason_counts: Counter[str] = Counter()

    for item in manifest.get("items", []):
        if not isinstance(item, dict):
            continue
        review_reasons = _collect_review_reasons(item)
        if not review_reasons:
            continue
        reason_counts.update(review_reasons)
        items.append(
            {
                "item_id": str(item.get("item_id") or ""),
                "item_name": str(item.get("item_name") or ""),
                "decision": str(item.get("decision") or ""),
                "target_folder": str(item.get("target_folder") or ""),
                "warnings": [str(value) for value in item.get("warnings", []) if isinstance(value, str)],
                "analysis_error": str(item.get("analysis_error") or "") or None,
                "review_reasons": review_reasons,
            }
        )

    return {
        **build_artifact_metadata(
            prefix="review-queue",
            provenance=compact_mapping(
                {
                    "source_manifest_run_id": str(manifest.get("run_id") or "") or None,
                    "source_manifest_generated_at": str(manifest.get("generated_at") or "") or None,
                    "source_manifest_schema_version": str(manifest.get("schema_version") or "") or None,
                }
            ),
        ),
        "summary": {
            "total_cases": len(items),
            "reason_counts": dict(reason_counts),
        },
        "items": items,
    }


def write_review_queue(*, manifest_path: Path, output_path: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = build_review_queue(manifest=manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _collect_review_reasons(item: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if item.get("analysis_error"):
        reasons.append("analysis_error")
    reasons.extend(
        f"warning:{warning}"
        for warning in item.get("warnings", [])
        if isinstance(warning, str) and warning
    )
    decision = str(item.get("decision") or "")
    if decision == "needs_review":
        reasons.append("decision:needs_review")
    return reasons
