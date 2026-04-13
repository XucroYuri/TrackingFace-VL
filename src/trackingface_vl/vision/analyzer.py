from __future__ import annotations

from typing import Any

from trackingface_vl.models import FaceFinding


def merge_face_findings(detector_finding: FaceFinding, vlm_payload: dict[str, Any]) -> FaceFinding:
    age_range = detector_finding.age_range or _normalize_optional_string(vlm_payload.get("age_range"))
    gender = detector_finding.gender_presentation or _normalize_gender_label(vlm_payload.get("gender_presentation"))
    vlm_face_visible = bool(vlm_payload.get("face_visible", False))
    merged_face_visible = detector_finding.face_visible or vlm_face_visible
    return FaceFinding(
        face_count=detector_finding.face_count,
        face_visible=merged_face_visible,
        face_occluded=bool(vlm_payload.get("face_occluded", detector_finding.face_occluded)),
        age_range=age_range,
        gender_presentation=gender,
    )


def _normalize_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_gender_label(value: Any) -> str | None:
    text = _normalize_optional_string(value)
    if text is None:
        return None
    lowered = text.lower()
    if lowered in {"woman", "female", "feminine"}:
        return "female"
    if lowered in {"man", "male", "masculine"}:
        return "male"
    return text
