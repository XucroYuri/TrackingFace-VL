from trackingface_vl.decision import decide_batch_action
from trackingface_vl.models import AnalysisRecord, FaceFinding, WatermarkFinding


def test_occluded_face_is_archived() -> None:
    record = AnalysisRecord(
        item_id="item-1",
        file_path="demo.jpg",
        watermark=WatermarkFinding(status="none", crop_bounds=None),
        face=FaceFinding(
            face_count=1,
            face_visible=True,
            face_occluded=True,
            age_range="adult",
            gender_presentation="female",
        ),
        has_person=True,
        content_summary="portrait",
        body_description="slim build",
    )

    decision = decide_batch_action(record)

    assert decision.action == "archive_occluded_face"
    assert decision.target_folder == "Face Occluded"
    assert "face:occluded" in decision.tags
    assert decision.explanation is not None
    assert decision.explanation.summary == "face is occluded"
    assert "face_occluded" in decision.explanation.evidence


def test_clear_face_is_kept() -> None:
    record = AnalysisRecord(
        item_id="item-2",
        file_path="demo-2.jpg",
        watermark=WatermarkFinding(status="crop", crop_bounds={"x1": 0, "y1": 0, "x2": 10, "y2": 10}),
        face=FaceFinding(
            face_count=1,
            face_visible=True,
            face_occluded=False,
            age_range="adult",
            gender_presentation="male",
        ),
        has_person=True,
        content_summary="studio portrait",
        body_description="athletic build",
    )

    decision = decide_batch_action(record)

    assert decision.action == "keep_clear_face"
    assert decision.target_folder == "Clear Face"
    assert "wm:cropped" in decision.tags
    assert "face:clear" in decision.tags


def test_analysis_error_routes_to_review() -> None:
    record = AnalysisRecord(
        item_id="item-3",
        file_path="demo-3.jpg",
        watermark=WatermarkFinding(status="none", crop_bounds=None),
        face=FaceFinding(
            face_count=0,
            face_visible=False,
            face_occluded=False,
            age_range=None,
            gender_presentation=None,
        ),
        has_person=False,
        content_summary="",
        body_description="",
        analysis_error="ollama unavailable",
    )

    decision = decide_batch_action(record)

    assert decision.action == "needs_review"
    assert decision.target_folder == "Needs Review"
    assert "decision:review" in decision.tags


def test_heavy_watermark_is_archived() -> None:
    record = AnalysisRecord(
        item_id="item-4",
        file_path="demo-4.jpg",
        watermark=WatermarkFinding(status="archive", crop_bounds=None, coverage_ratio=0.65),
        face=FaceFinding(
            face_count=1,
            face_visible=True,
            face_occluded=False,
            age_range="adult",
            gender_presentation="female",
        ),
        has_person=True,
        content_summary="portrait",
        body_description="slim build",
    )

    decision = decide_batch_action(record)

    assert decision.action == "archive_heavy_watermark"
    assert decision.target_folder == "No Visible Face"
    assert "wm:archive" in decision.tags
