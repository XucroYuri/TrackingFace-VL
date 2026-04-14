from __future__ import annotations

from pathlib import Path
from typing import Any

from trackingface_vl.manifest import load_run_manifest, write_run_manifest
from trackingface_vl.models import AnalysisRecord, DecisionExplanation, FaceFinding, WatermarkFinding
from trackingface_vl.pipeline import finalize_record


def replay_manifest(*, manifest_path: Path, output_path: Path | None = None) -> dict[str, object]:
    payload = load_run_manifest(manifest_path)
    records = [
        finalize_record(_record_from_item(item))
        for item in payload.get("items", [])
        if isinstance(item, dict)
    ]
    config = dict(payload.get("config") or {}) if isinstance(payload.get("config"), dict) else {}
    runtime = dict(config.get("runtime") or {}) if isinstance(config.get("runtime"), dict) else {}
    if payload.get("run_id"):
        runtime["replay_of_run_id"] = str(payload["run_id"])
    config["runtime"] = runtime

    resolved_output = output_path or manifest_path.with_name(f"replayed-{manifest_path.name}")
    write_run_manifest(
        resolved_output,
        config=config,
        records=records,
    )
    return load_run_manifest(resolved_output)


def _record_from_item(item: dict[str, Any]) -> AnalysisRecord:
    face_payload = item.get("face") or {}
    watermark_payload = item.get("watermark") or {}
    explanation_payload = item.get("decision_explanation") or {}
    return AnalysisRecord(
        item_id=str(item.get("item_id") or ""),
        item_name=str(item.get("item_name") or "") or None,
        file_path=str(item.get("file_path") or ""),
        watermark=WatermarkFinding(
            status=str(watermark_payload.get("status") or "none"),
            crop_bounds=_coerce_crop_bounds(watermark_payload.get("crop_bounds")),
            coverage_ratio=float(watermark_payload.get("coverage_ratio") or 0.0),
            centered=bool(watermark_payload.get("centered", False)),
        ),
        face=FaceFinding(
            face_count=int(face_payload.get("face_count") or 0),
            face_visible=bool(face_payload.get("face_visible", False)),
            face_occluded=bool(face_payload.get("face_occluded", False)),
            age_range=str(face_payload.get("age_range") or "") or None,
            gender_presentation=str(face_payload.get("gender_presentation") or "") or None,
        ),
        has_person=bool(item.get("has_person", False)),
        content_summary=str(item.get("content_summary") or ""),
        body_description=str(item.get("body_description") or ""),
        source_folder_ids=[str(value) for value in item.get("source_folder_ids", []) if isinstance(value, str)],
        decision=str(item.get("decision") or "") or None,
        decision_reason=str(item.get("decision_reason") or "") or None,
        decision_explanation=_coerce_explanation(explanation_payload),
        target_folder=str(item.get("target_folder") or "") or None,
        tags=[str(value) for value in item.get("tags", []) if isinstance(value, str)],
        annotation=str(item.get("annotation") or "") or None,
        analysis_error=str(item.get("analysis_error") or "") or None,
        warnings=[str(value) for value in item.get("warnings", []) if isinstance(value, str)],
        source_fingerprint=dict(item.get("source_fingerprint") or {}) or None,
    )


def _coerce_crop_bounds(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    return {key: int(raw) for key, raw in value.items() if key in {"x1", "y1", "x2", "y2"}}


def _coerce_explanation(value: Any) -> DecisionExplanation | None:
    if not isinstance(value, dict):
        return None
    summary = str(value.get("summary") or "")
    if not summary:
        return None
    return DecisionExplanation(
        summary=summary,
        source=str(value.get("source") or "decision_engine"),
        evidence=[str(item) for item in value.get("evidence", []) if isinstance(item, str)],
    )
