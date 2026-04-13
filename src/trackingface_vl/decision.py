from __future__ import annotations

from trackingface_vl.models import AnalysisRecord, BatchDecision


def decide_batch_action(record: AnalysisRecord) -> BatchDecision:
    if record.analysis_error:
        return BatchDecision(
            action="needs_review",
            reason=record.analysis_error,
            target_folder="Needs Review",
            tags=["decision:review"],
        )

    if record.watermark.status == "archive":
        return BatchDecision(
            action="archive_heavy_watermark",
            reason="watermark coverage is too high",
            target_folder="No Visible Face",
            tags=["person:yes" if record.has_person else "person:no", "wm:archive", "decision:archive"],
        )

    tags: list[str] = [
        "person:yes" if record.has_person else "person:no",
        "wm:cropped" if record.watermark.status == "crop" else f"wm:{record.watermark.status}",
    ]
    if record.face.face_occluded:
        tags.append("face:occluded")
        return BatchDecision(
            action="archive_occluded_face",
            reason="face is occluded",
            target_folder="Face Occluded",
            tags=tags + ["decision:archive"],
        )
    if not record.face.face_visible:
        tags.append("face:not-visible")
        return BatchDecision(
            action="archive_no_visible_face",
            reason="face is not visible",
            target_folder="No Visible Face",
            tags=tags + ["decision:archive"],
        )

    tags.append("face:clear")
    return BatchDecision(
        action="keep_clear_face",
        reason="face is visible",
        target_folder="Clear Face",
        tags=tags + ["decision:keep"],
    )
