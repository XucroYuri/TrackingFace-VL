from __future__ import annotations

from trackingface_vl.models import AnalysisRecord, BatchDecision, DecisionExplanation


def decide_batch_action(record: AnalysisRecord) -> BatchDecision:
    if record.analysis_error:
        return _decision(
            action="needs_review",
            reason=record.analysis_error,
            target_folder="Needs Review",
            tags=["decision:review"],
            evidence=["analysis_error", *_warning_evidence(record)],
        )

    if record.watermark.status == "archive":
        return _decision(
            action="archive_heavy_watermark",
            reason="watermark coverage is too high",
            target_folder="No Visible Face",
            tags=["person:yes" if record.has_person else "person:no", "wm:archive", "decision:archive"],
            evidence=["watermark_archive", *_warning_evidence(record)],
        )

    tags: list[str] = [
        "person:yes" if record.has_person else "person:no",
        "wm:cropped" if record.watermark.status == "crop" else f"wm:{record.watermark.status}",
    ]
    if record.face.face_occluded:
        tags.append("face:occluded")
        return _decision(
            action="archive_occluded_face",
            reason="face is occluded",
            target_folder="Face Occluded",
            tags=tags + ["decision:archive"],
            evidence=["face_occluded", *_warning_evidence(record)],
        )
    if not record.face.face_visible:
        tags.append("face:not-visible")
        return _decision(
            action="archive_no_visible_face",
            reason="face is not visible",
            target_folder="No Visible Face",
            tags=tags + ["decision:archive"],
            evidence=["face_not_visible", *_warning_evidence(record)],
        )

    tags.append("face:clear")
    return _decision(
        action="keep_clear_face",
        reason="face is visible",
        target_folder="Clear Face",
        tags=tags + ["decision:keep"],
        evidence=["face_visible", *_warning_evidence(record)],
    )


def _decision(
    *,
    action: str,
    reason: str,
    target_folder: str,
    tags: list[str],
    evidence: list[str],
) -> BatchDecision:
    return BatchDecision(
        action=action,
        reason=reason,
        target_folder=target_folder,
        tags=tags,
        explanation=DecisionExplanation(summary=reason, evidence=evidence),
    )


def _warning_evidence(record: AnalysisRecord) -> list[str]:
    return [f"warning:{warning}" for warning in record.warnings if warning]
