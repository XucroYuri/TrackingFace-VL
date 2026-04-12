from __future__ import annotations

from trackingface_vl.models import AnalysisRecord, BatchDecision


def decide_batch_action(record: AnalysisRecord) -> BatchDecision:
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
            tags=tags,
        )
    if not record.face.face_visible:
        tags.append("face:not-visible")
        return BatchDecision(
            action="archive_no_visible_face",
            reason="face is not visible",
            target_folder="No Visible Face",
            tags=tags,
        )

    tags.append("face:clear")
    return BatchDecision(
        action="keep_clear_face",
        reason="face is visible",
        target_folder="Clear Face",
        tags=tags,
    )
