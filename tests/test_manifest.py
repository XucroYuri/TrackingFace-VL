import json
from pathlib import Path

from trackingface_vl.manifest import summarize_records, write_jsonl_manifest
from trackingface_vl.models import AnalysisRecord, FaceFinding, WatermarkFinding


def test_manifest_writer_persists_jsonl(tmp_path: Path) -> None:
    output_path = tmp_path / "results.jsonl"
    record = AnalysisRecord(
        item_id="item-1",
        file_path="demo.jpg",
        watermark=WatermarkFinding(status="none", crop_bounds=None),
        face=FaceFinding(
            face_count=0,
            face_visible=False,
            face_occluded=False,
            age_range=None,
            gender_presentation=None,
        ),
        has_person=False,
        content_summary="empty frame",
        body_description="",
    )

    write_jsonl_manifest(output_path, [record])

    lines = output_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["item_id"] == "item-1"


def test_manifest_summary_counts_decisions() -> None:
    records = [
        AnalysisRecord(
            item_id="item-1",
            file_path="a.jpg",
            watermark=WatermarkFinding(status="none", crop_bounds=None),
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
            decision="keep_clear_face",
        ),
        AnalysisRecord(
            item_id="item-2",
            file_path="b.jpg",
            watermark=WatermarkFinding(status="crop", crop_bounds={"x1": 0, "y1": 0, "x2": 10, "y2": 10}),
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
            decision="archive_occluded_face",
        ),
    ]

    summary = summarize_records(records)

    assert summary["total"] == 2
    assert summary["decisions"]["keep_clear_face"] == 1
    assert summary["decisions"]["archive_occluded_face"] == 1
