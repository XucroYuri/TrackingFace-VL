from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from trackingface_vl.models import AnalysisRecord

RUN_SCHEMA_VERSION = "2.0"


def write_jsonl_manifest(path: Path, records: list[AnalysisRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def summarize_records(
    records: list[AnalysisRecord],
    *,
    extra_metrics: dict[str, object] | None = None,
) -> dict[str, object]:
    decisions = Counter(record.decision or "unassigned" for record in records)
    summary = {
        "total": len(records),
        "decisions": dict(decisions),
        "warning_count": sum(len(record.warnings) for record in records),
        "analysis_error_count": sum(1 for record in records if record.analysis_error),
    }
    if extra_metrics:
        summary.update(extra_metrics)
    return summary


def write_run_manifest(
    path: Path,
    *,
    config: dict[str, object],
    records: list[AnalysisRecord],
    summary_metrics: dict[str, object] | None = None,
    run_id: str | None = None,
    generated_at: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": RUN_SCHEMA_VERSION,
        "run_id": run_id or f"run-{uuid4().hex[:12]}",
        "generated_at": generated_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": config,
        "summary": summarize_records(records, extra_metrics=summary_metrics),
        "items": [record.to_dict() for record in records],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_run_manifest(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))
