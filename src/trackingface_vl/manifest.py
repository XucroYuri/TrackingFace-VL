from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from trackingface_vl.models import AnalysisRecord


def write_jsonl_manifest(path: Path, records: list[AnalysisRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def summarize_records(records: list[AnalysisRecord]) -> dict[str, object]:
    decisions = Counter(record.decision or "unassigned" for record in records)
    return {
        "total": len(records),
        "decisions": dict(decisions),
    }
