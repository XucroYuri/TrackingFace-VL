from trackingface_vl.evaluation import build_eval_report, build_run_diff


def test_build_eval_report_summarizes_manifest() -> None:
    manifest = {
        "schema_version": "2.0",
        "run_id": "run-123",
        "generated_at": "2026-04-14T03:00:00+08:00",
        "config": {"runtime": {"vlm_backend": "transformers"}},
        "summary": {"total": 2},
        "items": [
            {
                "item_id": "ITEM-1",
                "decision": "keep_clear_face",
                "warnings": ["watermark_review_required"],
                "analysis_error": None,
            },
            {
                "item_id": "ITEM-2",
                "decision": "needs_review",
                "warnings": [],
                "analysis_error": "vlm unavailable",
            },
        ],
    }

    report = build_eval_report(manifest=manifest)

    assert report["schema_version"]
    assert report["run_id"]
    assert report["generated_at"]
    assert report["provenance"]["source_manifest_run_id"] == "run-123"
    assert report["provenance"]["source_manifest_generated_at"] == "2026-04-14T03:00:00+08:00"
    assert report["provenance"]["source_manifest_schema_version"] == "2.0"
    assert report["summary"]["total_items"] == 2
    assert report["summary"]["decision_counts"]["keep_clear_face"] == 1
    assert report["summary"]["decision_counts"]["needs_review"] == 1
    assert report["summary"]["warning_count"] == 1
    assert report["summary"]["analysis_error_count"] == 1
    assert report["runtime"]["vlm_backend"] == "transformers"
    assert report["manifest_summary"]["total"] == 2


def test_build_run_diff_reports_changed_added_and_removed_items() -> None:
    baseline = {
        "run_id": "run-base",
        "generated_at": "2026-04-14T01:00:00+08:00",
        "summary": {"total": 2},
        "items": [
            {"item_id": "ITEM-1", "decision": "keep_clear_face", "warnings": []},
            {"item_id": "ITEM-2", "decision": "needs_review", "warnings": []},
        ],
    }
    candidate = {
        "run_id": "run-candidate",
        "generated_at": "2026-04-14T02:00:00+08:00",
        "summary": {"total": 3},
        "items": [
            {"item_id": "ITEM-1", "decision": "archive_occluded_face", "warnings": ["face_detector_unavailable"]},
            {"item_id": "ITEM-3", "decision": "keep_clear_face", "warnings": []},
        ],
    }

    diff = build_run_diff(baseline=baseline, candidate=candidate)

    assert diff["schema_version"]
    assert diff["run_id"]
    assert diff["generated_at"]
    assert diff["summary"]["added_item_ids"] == ["ITEM-3"]
    assert diff["summary"]["removed_item_ids"] == ["ITEM-2"]
    assert diff["summary"]["changed_decisions"] == [
        {
            "item_id": "ITEM-1",
            "baseline_decision": "keep_clear_face",
            "candidate_decision": "archive_occluded_face",
        }
    ]
    assert diff["summary"]["changed_warnings"] == [
        {
            "item_id": "ITEM-1",
            "baseline_warnings": [],
            "candidate_warnings": ["face_detector_unavailable"],
        }
    ]
    assert diff["baseline_run_id"] == "run-base"
    assert diff["baseline_generated_at"] == "2026-04-14T01:00:00+08:00"
    assert diff["candidate_run_id"] == "run-candidate"
    assert diff["candidate_generated_at"] == "2026-04-14T02:00:00+08:00"
    assert diff["baseline_summary"]["total"] == 2
    assert diff["candidate_summary"]["total"] == 3


def test_build_run_diff_treats_analysis_error_changes_as_a_diff() -> None:
    baseline = {
        "items": [
            {
                "item_id": "ITEM-1",
                "decision": "needs_review",
                "warnings": [],
                "analysis_error": "vlm unavailable",
            }
        ],
    }
    candidate = {
        "items": [
            {
                "item_id": "ITEM-1",
                "decision": "needs_review",
                "warnings": [],
                "analysis_error": None,
            }
        ],
    }

    diff = build_run_diff(baseline=baseline, candidate=candidate)

    assert diff["summary"]["unchanged_count"] == 0
    assert diff["summary"]["changed_errors"] == [
        {
            "item_id": "ITEM-1",
            "baseline_error": "vlm unavailable",
            "candidate_error": "",
        }
    ]
