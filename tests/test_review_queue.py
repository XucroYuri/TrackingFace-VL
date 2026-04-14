from trackingface_vl.review_queue import build_review_queue


def test_review_queue_collects_items_with_warnings_and_errors() -> None:
    manifest = {
        "schema_version": "2.0",
        "run_id": "run-123",
        "generated_at": "2026-04-14T03:00:00+08:00",
        "items": [
            {
                "item_id": "ITEM-1",
                "item_name": "needs review",
                "decision": "needs_review",
                "target_folder": "Needs Review",
                "warnings": ["watermark_review_required"],
                "analysis_error": "vlm unavailable",
            },
            {
                "item_id": "ITEM-2",
                "item_name": "clear face",
                "decision": "keep_clear_face",
                "target_folder": "Clear Face",
                "warnings": [],
                "analysis_error": None,
            },
        ],
    }

    queue = build_review_queue(manifest=manifest)

    assert queue["schema_version"]
    assert queue["run_id"]
    assert queue["generated_at"]
    assert queue["provenance"]["source_manifest_run_id"] == "run-123"
    assert queue["provenance"]["source_manifest_generated_at"] == "2026-04-14T03:00:00+08:00"
    assert queue["summary"]["total_cases"] == 1
    assert queue["summary"]["reason_counts"]["analysis_error"] == 1
    assert queue["summary"]["reason_counts"]["warning:watermark_review_required"] == 1
    assert queue["items"][0]["item_id"] == "ITEM-1"
    assert queue["items"][0]["review_reasons"] == [
        "analysis_error",
        "warning:watermark_review_required",
        "decision:needs_review",
    ]
