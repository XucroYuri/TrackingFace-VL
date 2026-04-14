from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4


ARTIFACT_SCHEMA_VERSION = "1.0"


def build_artifact_metadata(
    *,
    prefix: str,
    provenance: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_id": f"{prefix}-{uuid4().hex[:12]}",
        "generated_at": timestamp_now(),
    }
    compacted = compact_mapping(provenance or {})
    if compacted:
        payload["provenance"] = compacted
    return payload


def compact_mapping(payload: dict[str, Any]) -> dict[str, object]:
    return {
        key: value
        for key, value in payload.items()
        if value is not None and value != "" and value != [] and value != {}
    }


def timestamp_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
