from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import requests

from trackingface_vl.config import AppConfig
from trackingface_vl.decision import decide_batch_action
from trackingface_vl.eagle_client import EagleClient
from trackingface_vl.image_io import read_image, write_image
from trackingface_vl.manifest import RUN_SCHEMA_VERSION, load_run_manifest, write_jsonl_manifest, write_run_manifest
from trackingface_vl.models import AnalysisRecord, DecisionExplanation, EagleItem, FaceFinding, WatermarkFinding
from trackingface_vl.vision.analyzer import merge_face_findings
from trackingface_vl.vision.face_analysis import InsightFaceAnalyzer
from trackingface_vl.vision.ollama_client import OllamaVisionClient
from trackingface_vl.vision.transformers_client import (
    TransformersVisionClient,
    should_prefer_transformers_backend,
    transformers_backend_state,
)
from trackingface_vl.watermark import (
    classify_watermark_action,
    crop_bounds_are_safe,
    crop_image_to_remove_corner_watermark,
    detect_corner_watermarks,
)


def build_eagle_client(config: AppConfig) -> EagleClient:
    library_path = _resolve_library_path(config)
    return EagleClient(
        base_url=config.eagle_base_url,
        library_path=library_path,
        tool_server_url=config.eagle_tool_url,
    )


def build_face_analyzer() -> InsightFaceAnalyzer:
    return InsightFaceAnalyzer()


def build_ollama_client(config: AppConfig) -> OllamaVisionClient:
    return OllamaVisionClient(
        base_url=config.ollama_base_url,
        model=config.ollama_model,
        timeout_seconds=config.ollama_timeout_seconds,
    )


def build_transformers_client(config: AppConfig) -> TransformersVisionClient:
    return TransformersVisionClient(
        model=config.transformers_model,
        endpoint=config.transformers_endpoint,
        device=config.transformers_device,
        max_new_tokens=config.transformers_max_new_tokens,
    )


def resolve_vlm_backend(config: AppConfig) -> str:
    backend = config.vlm_backend.strip().lower()
    if backend in {"transformers", "ollama"}:
        return backend
    if backend != "auto":
        raise ValueError(f"Unsupported VLM backend: {config.vlm_backend}")
    return "transformers" if should_prefer_transformers_backend(transformers_backend_state()) else "ollama"


def build_vlm_client(config: AppConfig) -> Any:
    backend = resolve_vlm_backend(config)
    if backend == "transformers":
        return build_transformers_client(config)
    return build_ollama_client(config)


def analyze_eagle_items(
    *,
    config: AppConfig,
    output_root: Path,
    root_folder_id: str | None = None,
    limit: int | None = None,
) -> Path:
    eagle_client = build_eagle_client(config)
    resolved_backend = resolve_vlm_backend(config)
    items = eagle_client.list_items(limit=limit, folder_id=root_folder_id)
    if limit is not None:
        items = items[:limit]
    cached_records = load_cached_records(output_root)
    face_analyzer: Any | None = None
    vlm_client: Any | None = None
    cache_hits = 0
    cache_misses = 0

    def get_vlm_client() -> Any:
        nonlocal vlm_client
        if vlm_client is None:
            vlm_client = build_vlm_client(config)
        return vlm_client

    records: list[AnalysisRecord] = []
    for item in items:
        cached_record = find_cached_record(cached_records=cached_records, item=item)
        if cached_record is not None:
            records.append(cached_record)
            cache_hits += 1
            continue
        cache_misses += 1
        if face_analyzer is None:
            face_analyzer = build_face_analyzer()
        records.append(analyze_single_item(item, face_analyzer=face_analyzer, get_vlm_client=get_vlm_client))

    output_root.mkdir(parents=True, exist_ok=True)
    write_jsonl_manifest(output_root / "results.jsonl", records)
    manifest_path = output_root / "latest.json"
    write_run_manifest(
        manifest_path,
        config={
            "root_folder_id": root_folder_id,
            "runtime": {
                "vlm_backend": resolved_backend,
                "ollama_model": config.ollama_model if resolved_backend == "ollama" else None,
                "transformers_model": config.transformers_model if resolved_backend == "transformers" else None,
            },
        },
        records=records,
        summary_metrics={
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
        },
    )
    return manifest_path


def analyze_single_item(
    item: EagleItem,
    *,
    face_analyzer: Any,
    vlm_client: Any | None = None,
    get_vlm_client: Callable[[], Any] | None = None,
) -> AnalysisRecord:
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
        return finalize_record(base_record)

    image_path = Path(item.file_path)
    try:
        image = read_image(image_path)
    except Exception:
        base_record.analysis_error = "unable to read image"
        return finalize_record(base_record)
    base_record.source_fingerprint = build_source_fingerprint(image_path, image=image)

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
    if watermark_status == "review":
        base_record.warnings.append("watermark_review_required")

    try:
        detector_face = face_analyzer.analyze_image(image_path)
    except Exception:
        detector_face = FaceFinding(face_count=0, face_visible=False, face_occluded=False)
        base_record.warnings.append("face_detector_unavailable")

    if detector_face.face_count > 0 and detector_face.face_visible and not detector_face.face_occluded:
        base_record.face = detector_face
        base_record.has_person = True
        return finalize_record(base_record)

    resolved_vlm_client = vlm_client
    if resolved_vlm_client is None and get_vlm_client is not None:
        resolved_vlm_client = get_vlm_client()
    if resolved_vlm_client is None:
        base_record.face = detector_face
        base_record.analysis_error = "vlm unavailable: client not configured"
        return finalize_record(base_record)

    try:
        vlm_payload = resolved_vlm_client.analyze_image(image_path)
    except Exception as exc:
        base_record.face = detector_face
        base_record.analysis_error = f"vlm unavailable: {exc}"
        return finalize_record(base_record)

    merged_face = merge_face_findings(detector_face, vlm_payload)
    if merged_face.face_count == 0 and bool(vlm_payload.get("face_visible")):
        merged_face.face_count = 1
    base_record.face = merged_face
    base_record.has_person = bool(vlm_payload.get("has_person", merged_face.face_count > 0))
    base_record.content_summary = str(vlm_payload.get("content_summary") or "")
    base_record.body_description = str(vlm_payload.get("body_description") or "")
    return finalize_record(base_record)


def apply_manifest(
    *,
    config: AppConfig,
    manifest_path: Path,
    crop_assets: bool = False,
    allow_warnings: bool = False,
) -> dict[str, object]:
    payload = load_run_manifest(manifest_path)
    validate_manifest_for_apply(payload=payload, allow_warnings=allow_warnings)
    root_folder_id = payload.get("config", {}).get("root_folder_id") if isinstance(payload.get("config"), dict) else None
    eagle_client = build_eagle_client(config)
    archive_folder_ids: dict[str, str] = {}
    tag_groups: dict[tuple[str, ...], list[str]] = {}
    folder_groups: dict[str, list[str]] = {}
    annotation_items: list[dict[str, str]] = []
    crop_jobs: list[tuple[str, Path, dict[str, Any]]] = []

    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        item_id = str(item["item_id"])
        tags = [str(tag) for tag in item.get("tags", [])]
        annotation = str(item.get("annotation") or "")
        if tags:
            tag_groups.setdefault(tuple(tags), []).append(item_id)
        if annotation:
            annotation_items.append({"id": item_id, "annotation": annotation})

        target_folder_name = item.get("target_folder")
        decision = str(item.get("decision") or "")
        if root_folder_id and isinstance(target_folder_name, str) and decision != "keep_clear_face":
            folder_groups.setdefault(target_folder_name, []).append(item_id)

        watermark = item.get("watermark", {})
        if crop_assets and isinstance(watermark, dict) and watermark.get("status") == "crop" and watermark.get("crop_bounds"):
            crop_jobs.append((item_id, Path(str(item["file_path"])), watermark["crop_bounds"]))

    for item_id, file_path, crop_bounds in crop_jobs:
        apply_crop_to_asset(file_path, crop_bounds)
        eagle_client.refresh_thumbnail(item_id=item_id)

    for tags_tuple, ids in tag_groups.items():
        eagle_client.add_tags(ids=ids, tags=list(tags_tuple))

    if annotation_items:
        if hasattr(eagle_client, "update_annotations"):
            for chunk in _chunked(annotation_items, size=20):
                eagle_client.update_annotations(items=chunk)
        else:
            for item in annotation_items:
                eagle_client.update_annotation(item_id=item["id"], annotation=item["annotation"])

    if root_folder_id:
        for target_folder_name, ids in folder_groups.items():
            folder_id = archive_folder_ids.get(target_folder_name)
            if folder_id is None:
                folder_id = eagle_client.ensure_child_folder(parent_folder_id=str(root_folder_id), name=target_folder_name)
                archive_folder_ids[target_folder_name] = folder_id
            eagle_client.add_to_folder(ids=ids, folder_id=folder_id)
            eagle_client.remove_from_folder(ids=ids, folder_id=str(root_folder_id))

    return payload.get("summary", {})


def apply_crop_to_asset(file_path: Path, crop_bounds: dict[str, Any]) -> None:
    image = read_image(file_path)

    x1 = int(crop_bounds["x1"])
    y1 = int(crop_bounds["y1"])
    x2 = int(crop_bounds["x2"])
    y2 = int(crop_bounds["y2"])
    expected_width = x2 - x1
    expected_height = y2 - y1
    current_height, current_width = image.shape[:2]
    if current_width < expected_width or current_height < expected_height:
        return

    if current_width == expected_width and current_height == expected_height:
        cropped = image.copy()
    else:
        if not crop_bounds_are_safe(width=current_width, height=current_height, crop_bounds=crop_bounds):
            return
        if current_width < x2 or current_height < y2:
            raise ValueError(f"Crop bounds no longer match source image dimensions for {file_path}")
        cropped = image[y1:y2, x1:x2]
        if cropped.size == 0:
            raise ValueError(f"Crop bounds produced empty image for {file_path}")

    cleaned = _apply_cleanup_crop(cropped)
    if cleaned.shape[:2] == image.shape[:2] and cleaned.shape[1] == current_width and cleaned.shape[0] == current_height:
        return
    write_image(file_path, cleaned)

    info_dir = file_path.parent
    metadata_path = info_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["width"] = int(cleaned.shape[1])
        metadata["height"] = int(cleaned.shape[0])
        metadata["resolutionWidth"] = int(cleaned.shape[1])
        metadata["resolutionHeight"] = int(cleaned.shape[0])
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")

    for thumbnail in info_dir.glob("*_thumbnail.*"):
        thumbnail.unlink(missing_ok=True)


def _apply_cleanup_crop(image: np.ndarray) -> np.ndarray:
    mask, boxes = detect_corner_watermarks(image)
    if not boxes:
        return image

    crop_result = crop_image_to_remove_corner_watermark(image, mask, boxes=boxes)
    crop_bounds = crop_result.get("meta", {}).get("crop_bounds")
    cleaned = crop_result["restored"]
    if not crop_bounds or cleaned.size == 0:
        return image
    if not crop_bounds_are_safe(width=image.shape[1], height=image.shape[0], crop_bounds=crop_bounds):
        return image

    retained_width_ratio = cleaned.shape[1] / float(max(1, image.shape[1]))
    retained_height_ratio = cleaned.shape[0] / float(max(1, image.shape[0]))
    if retained_width_ratio < 0.7 or retained_height_ratio < 0.7:
        return image
    return cleaned


def _chunked(items: list[dict[str, str]], *, size: int) -> list[list[dict[str, str]]]:
    return [items[index:index + size] for index in range(0, len(items), size)]


def load_cached_records(output_root: Path) -> dict[str, AnalysisRecord]:
    manifest_path = output_root / "latest.json"
    if not manifest_path.exists():
        return {}
    payload = load_run_manifest(manifest_path)
    records: dict[str, AnalysisRecord] = {}
    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("item_id") or "")
        if item_id:
            records[item_id] = _analysis_record_from_payload(item)
    return records


def find_cached_record(*, cached_records: dict[str, AnalysisRecord], item: EagleItem) -> AnalysisRecord | None:
    cached_record = cached_records.get(item.item_id)
    if cached_record is None or not cached_record.source_fingerprint or cached_record.analysis_error:
        return None
    current_fingerprint = build_item_source_fingerprint(item)
    if current_fingerprint is None:
        return None
    if all(
        int(current_fingerprint.get(key) or 0) == int(cached_record.source_fingerprint.get(key) or 0)
        for key in ("size_bytes", "modified_at_ns", "width", "height")
    ):
        cached_record.item_name = item.name
        if item.file_path:
            cached_record.file_path = item.file_path
        cached_record.source_folder_ids = list(item.folders)
        cached_record.source_fingerprint = current_fingerprint
        return cached_record
    return None


def build_source_fingerprint(path: Path, *, image: np.ndarray | None = None) -> dict[str, object] | None:
    if not path.exists():
        return None
    stat = path.stat()
    width = 0
    height = 0
    resolved_image = image
    if resolved_image is None:
        try:
            resolved_image = read_image(path)
        except Exception:
            resolved_image = None
    if resolved_image is not None:
        height, width = resolved_image.shape[:2]
    return {
        "size_bytes": int(stat.st_size),
        "modified_at_ns": int(stat.st_mtime_ns),
        "width": int(width),
        "height": int(height),
    }


def build_item_source_fingerprint(item: EagleItem) -> dict[str, object] | None:
    if not item.file_path:
        return None
    path = Path(item.file_path)
    if not path.exists():
        return None
    stat = path.stat()
    return {
        "size_bytes": int(stat.st_size),
        "modified_at_ns": int(stat.st_mtime_ns),
        "width": int(item.width),
        "height": int(item.height),
    }


def validate_manifest_for_apply(*, payload: dict[str, object], allow_warnings: bool) -> None:
    schema_version = str(payload.get("schema_version") or "")
    if schema_version and schema_version != RUN_SCHEMA_VERSION:
        raise ValueError(
            f"Refusing to apply manifest with schema_version={schema_version}; supported schema_version={RUN_SCHEMA_VERSION}"
        )

    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("item_id") or "")
        warnings = [str(value) for value in item.get("warnings", []) if isinstance(value, str)]
        if warnings and not allow_warnings:
            raise ValueError(
                f"Refusing to apply manifest with warnings for item {item_id or '<unknown>'}; run review-queue or pass --allow-warnings"
            )
        if not source_fingerprint_matches_item(item):
            raise ValueError(
                f"Refusing to apply manifest because source fingerprint drift was detected for item {item_id or '<unknown>'}"
            )


def source_fingerprint_matches_item(item: dict[str, Any]) -> bool:
    fingerprint = item.get("source_fingerprint")
    if not isinstance(fingerprint, dict) or not fingerprint:
        return True
    file_path = Path(str(item.get("file_path") or ""))
    current = build_source_fingerprint(file_path)
    if current is None:
        return False
    return all(
        int(current.get(key) or 0) == int(fingerprint.get(key) or 0)
        for key in ("size_bytes", "modified_at_ns", "width", "height")
    )


def _analysis_record_from_payload(item: dict[str, Any]) -> AnalysisRecord:
    face_payload = item.get("face") if isinstance(item.get("face"), dict) else {}
    watermark_payload = item.get("watermark") if isinstance(item.get("watermark"), dict) else {}
    explanation_payload = item.get("decision_explanation") if isinstance(item.get("decision_explanation"), dict) else {}
    return AnalysisRecord(
        item_id=str(item.get("item_id") or ""),
        item_name=str(item.get("item_name") or "") or None,
        file_path=str(item.get("file_path") or ""),
        watermark=WatermarkFinding(
            status=str(watermark_payload.get("status") or "none"),
            crop_bounds=_coerce_crop_bounds(watermark_payload.get("crop_bounds")),
            coverage_ratio=float(watermark_payload.get("coverage_ratio") or 0.0),
            centered=bool(watermark_payload.get("centered", False)),
        ),
        face=FaceFinding(
            face_count=int(face_payload.get("face_count") or 0),
            face_visible=bool(face_payload.get("face_visible", False)),
            face_occluded=bool(face_payload.get("face_occluded", False)),
            age_range=str(face_payload.get("age_range") or "") or None,
            gender_presentation=str(face_payload.get("gender_presentation") or "") or None,
        ),
        has_person=bool(item.get("has_person", False)),
        content_summary=str(item.get("content_summary") or ""),
        body_description=str(item.get("body_description") or ""),
        source_folder_ids=[str(value) for value in item.get("source_folder_ids", []) if isinstance(value, str)],
        decision=str(item.get("decision") or "") or None,
        decision_reason=str(item.get("decision_reason") or "") or None,
        decision_explanation=_coerce_explanation(explanation_payload),
        target_folder=str(item.get("target_folder") or "") or None,
        tags=[str(value) for value in item.get("tags", []) if isinstance(value, str)],
        annotation=str(item.get("annotation") or "") or None,
        analysis_error=str(item.get("analysis_error") or "") or None,
        warnings=[str(value) for value in item.get("warnings", []) if isinstance(value, str)],
        source_fingerprint=dict(item.get("source_fingerprint") or {}) or None,
    )


def _coerce_crop_bounds(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    return {key: int(raw) for key, raw in value.items() if key in {"x1", "y1", "x2", "y2"}}


def _coerce_explanation(value: dict[str, Any]) -> DecisionExplanation | None:
    summary = str(value.get("summary") or "")
    if not summary:
        return None
    return DecisionExplanation(
        summary=summary,
        source=str(value.get("source") or "decision_engine"),
        evidence=[str(entry) for entry in value.get("evidence", []) if isinstance(entry, str)],
    )


def finalize_record(record: AnalysisRecord) -> AnalysisRecord:
    decision = decide_batch_action(record)
    record.decision = decision.action
    record.decision_reason = decision.reason
    record.decision_explanation = decision.explanation
    record.target_folder = decision.target_folder
    record.tags = decision.tags
    record.annotation = build_annotation(record)
    return record


def build_annotation(record: AnalysisRecord) -> str:
    segments = [
        f"decision={record.decision or 'unknown'}",
        f"decision_reason={record.decision_reason or 'unknown'}",
        f"person={record.has_person}",
        f"face_visible={record.face.face_visible}",
        f"face_occluded={record.face.face_occluded}",
        f"age={record.face.age_range or 'unknown'}",
        f"gender={record.face.gender_presentation or 'unknown'}",
        f"watermark={record.watermark.status}",
    ]
    if record.content_summary:
        segments.append(f"summary={record.content_summary}")
    if record.analysis_error:
        segments.append(f"error={record.analysis_error}")
    if record.warnings:
        segments.append(f"warnings={','.join(record.warnings)}")
    return "; ".join(segments)


def _resolve_library_path(config: AppConfig) -> Path:
    payload = requests_get_json(f"{config.eagle_tool_url}/api/tools/call", {"tool": "get_app_info", "params": {}})
    library_path = payload.get("data", {}).get("libraryPath")
    if not isinstance(library_path, str) or not library_path:
        raise RuntimeError(f"Unable to resolve Eagle library path: {payload}")
    return Path(library_path)


def requests_get_json(url: str, body: dict[str, object]) -> dict[str, object]:
    session = requests.Session()
    session.trust_env = False
    response = session.post(url, json=body, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success", False):
        raise RuntimeError(f"Eagle tool request failed: {payload}")
    return payload
