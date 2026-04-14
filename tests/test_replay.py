import json
from pathlib import Path

from trackingface_vl.replay import replay_manifest


def test_replay_manifest_recomputes_decision_metadata(tmp_path: Path) -> None:
    manifest_path = tmp_path / "latest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": "run-123",
                "config": {"root_folder_id": "ROOT", "runtime": {"vlm_backend": "transformers"}},
                "items": [
                    {
                        "item_id": "ITEM-1",
                        "item_name": "demo",
                        "file_path": "demo.jpg",
                        "watermark": {"status": "crop", "crop_bounds": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}},
                        "face": {
                            "face_count": 1,
                            "face_visible": True,
                            "face_occluded": False,
                            "age_range": "adult",
                            "gender_presentation": "female",
                        },
                        "has_person": True,
                        "content_summary": "portrait",
                        "body_description": "slim build",
                        "source_folder_ids": ["ROOT"],
                        "decision": None,
                        "decision_reason": None,
                        "decision_explanation": None,
                        "target_folder": None,
                        "tags": [],
                        "annotation": None,
                        "analysis_error": None,
                        "warnings": [],
                        "source_fingerprint": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    payload = replay_manifest(manifest_path=manifest_path, output_path=tmp_path / "replayed.json")

    assert payload["config"]["runtime"]["replay_of_run_id"] == "run-123"
    assert payload["items"][0]["decision"] == "keep_clear_face"
    assert payload["items"][0]["decision_reason"] == "face is visible"
    assert payload["items"][0]["decision_explanation"]["summary"] == "face is visible"
    assert "decision_reason=face is visible" in payload["items"][0]["annotation"]
