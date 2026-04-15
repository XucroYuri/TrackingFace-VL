from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trackingface_vl.config import AppConfig
from trackingface_vl.image_io import read_image
from trackingface_vl.manifest import write_jsonl_manifest
from trackingface_vl.models import AnalysisRecord, FaceFinding, WatermarkFinding
from trackingface_vl.pipeline import (
    apply_crop_to_asset,
    build_eagle_client,
    build_face_analyzer,
)
from trackingface_vl.watermark import classify_watermark_action, crop_image_to_remove_corner_watermark, detect_corner_watermarks

import numpy as np


def cleanup_eagle_folder(
    *,
    root_folder_id: str,
    output_root: Path,
    eagle_client: Any | None = None,
    face_analyzer: Any | None = None,
    vlm_client: Any | None = None,
    config: AppConfig | None = None,
) -> dict[str, object]:
    resolved_config = config or AppConfig()
    resolved_eagle_client = eagle_client or build_eagle_client(resolved_config)
    resolved_face_analyzer = face_analyzer or build_face_analyzer()

    items = resolved_eagle_client.list_items(limit=0, folder_id=root_folder_id)
    records: list[AnalysisRecord] = []
    summary = {
        "total": len(items),
        "trashed": 0,
        "trashed_after_crop_recheck": 0,
        "cropped": 0,
        "kept": 0,
    }

    output_root.mkdir(parents=True, exist_ok=True)
    initial_keep_items: list[Any] = []
    initial_trash_ids: list[str] = []

    for item in items:
        first_record = analyze_cleanup_item(item, face_analyzer=resolved_face_analyzer)
        first_record.decision = _decision_for_cleanup(first_record)
        records.append(first_record)

        if _should_trash(first_record):
            initial_trash_ids.append(item.item_id)
            continue
        initial_keep_items.append(item)

    for ids_chunk in _chunked(initial_trash_ids, size=50):
        resolved_eagle_client.move_to_trash(ids=ids_chunk)
    summary["trashed"] = len(initial_trash_ids)

    post_crop_trash_ids: list[str] = []
    for item in initial_keep_items:
        current_record = records_for_item(records, item.item_id)[0]
        watermark = current_record.watermark
        if watermark.status == "crop" and watermark.crop_bounds and item.file_path:
            apply_crop_to_asset(Path(item.file_path), watermark.crop_bounds)
            resolved_eagle_client.refresh_thumbnail(item_id=item.item_id)
            summary["cropped"] += 1

            second_record = analyze_cleanup_item(item, face_analyzer=resolved_face_analyzer)
            second_record.decision = _decision_for_cleanup(second_record)
            second_record.annotation = "post_crop_recheck"
            records.append(second_record)
            if _should_trash(second_record):
                post_crop_trash_ids.append(item.item_id)
                continue

        summary["kept"] += 1

    for ids_chunk in _chunked(post_crop_trash_ids, size=50):
        resolved_eagle_client.move_to_trash(ids=ids_chunk)
    summary["trashed_after_crop_recheck"] = len(post_crop_trash_ids)

    write_jsonl_manifest(output_root / "results.jsonl", records)
    payload = {
        "config": {"root_folder_id": root_folder_id},
        "summary": summary,
        "items": [record.to_dict() for record in records],
    }
    (output_root / "latest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def analyze_cleanup_item(item: Any, *, face_analyzer: Any) -> AnalysisRecord:
    base_record = AnalysisRecord(
        item_id=item.item_id,
        item_name=item.name,
        file_path=item.file_path or "",
        watermark=WatermarkFinding(status="none", crop_bounds=None),
        face=FaceFinding(face_count=0, face_visible=False, face_occluded=False),
        has_person=False,
        content_summary="",
        body_description="",
        source_folder_ids=list(item.folders),
    )
    if not item.file_path:
        base_record.analysis_error = "missing Eagle file path"
        return base_record

    image_path = Path(item.file_path)
    try:
        image = read_image(image_path)
    except Exception:
        base_record.analysis_error = "unable to read image"
        return base_record

    corner_mask, corner_boxes = detect_corner_watermarks(image)
    coverage_ratio = float(np.count_nonzero(corner_mask)) / float(max(1, image.shape[0] * image.shape[1]))
    watermark_status = classify_watermark_action(
        coverage_ratio=coverage_ratio,
        centered=False,
        has_boxes=bool(corner_boxes),
    )
    crop_bounds = None
    if watermark_status == "crop":
        crop_result = crop_image_to_remove_corner_watermark(image, corner_mask, boxes=corner_boxes)
        crop_bounds = crop_result["meta"]["crop_bounds"]
        if not crop_bounds:
            watermark_status = "none"
    base_record.watermark = WatermarkFinding(
        status=watermark_status,
        crop_bounds=crop_bounds,
        coverage_ratio=coverage_ratio,
        centered=False,
    )

    try:
        detector_face = face_analyzer.analyze_image(image_path)
    except Exception:
        detector_face = FaceFinding(face_count=0, face_visible=False, face_occluded=False)

    base_record.face = detector_face
    base_record.has_person = detector_face.face_count > 0
    return base_record


def _should_trash(record: AnalysisRecord) -> bool:
    if not record.has_person:
        return True
    if record.face.face_count != 1:
        return True
    if not record.face.face_visible:
        return True
    if record.face.face_occluded:
        return True
    return False


def records_for_item(records: list[AnalysisRecord], item_id: str) -> list[AnalysisRecord]:
    return [record for record in records if record.item_id == item_id]


def _decision_for_cleanup(record: AnalysisRecord) -> str:
    if not record.has_person:
        return "trash:no_person"
    if record.face.face_count == 0:
        return "trash:no_face"
    if record.face.face_count > 1:
        return "trash:multi_face"
    if not record.face.face_visible:
        return "trash:face_not_visible"
    if record.face.face_occluded:
        return "trash:face_occluded"
    if record.watermark.status == "crop":
        return "keep:crop_watermark"
    return "keep:clear"


def _chunked(items: list[str], *, size: int) -> list[list[str]]:
    return [items[index:index + size] for index in range(0, len(items), size)]
