from __future__ import annotations

import json
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any

from trackingface_vl.image_io import read_image


SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}


def get_image_dimensions(path: Path) -> dict[str, int] | None:
    if not path.exists():
        return None
    try:
        image = read_image(path)
    except Exception:
        return None
    return {"width": int(image.shape[1]), "height": int(image.shape[0])}


def index_source_roots(source_roots: list[Path]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for root in source_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            entries.append(
                {
                    "path": str(path),
                    "root": str(root),
                    "file_name": path.name,
                    "normalized_file_name": normalize_file_name(path.name),
                    "parent_folder_name": path.parent.name,
                    "suffix": path.suffix.lower(),
                    "size_bytes": path.stat().st_size,
                }
            )
    return {
        "source_roots": [str(root) for root in source_roots],
        "entry_count": len(entries),
        "entries": entries,
    }


def build_recovery_map(*, incident_report: dict[str, Any], source_index: dict[str, Any]) -> dict[str, Any]:
    exact_lookup: dict[str, list[dict[str, Any]]] = {}
    normalized_lookup: dict[str, list[dict[str, Any]]] = {}
    folder_lookup: dict[str, list[dict[str, Any]]] = {}
    for entry in source_index.get("entries", []):
        if not isinstance(entry, dict):
            continue
        exact_lookup.setdefault(str(entry.get("file_name", "")).lower(), []).append(entry)
        normalized_lookup.setdefault(str(entry.get("normalized_file_name", "")), []).append(entry)
        folder_lookup.setdefault(_entry_parent_folder_name(entry), []).append(entry)

    items: list[dict[str, Any]] = []
    unique_matches = 0
    safe_unique_matches = 0
    unsafe_unique_matches = 0
    ambiguous_matches = 0
    missing_matches = 0

    for folder in incident_report.get("folders", []):
        if not isinstance(folder, dict):
            continue
        for incident in folder.get("incidents", []):
            if not isinstance(incident, dict):
                continue
            file_path = Path(str(incident.get("file_path") or ""))
            file_name = file_path.name
            folder_name = str(folder.get("folder_name") or "")
            target_dimensions = get_image_dimensions(file_path)
            candidates, match_strategy = _resolve_source_candidates(
                file_name=file_name,
                folder_name=folder_name,
                exact_lookup=exact_lookup,
                normalized_lookup=normalized_lookup,
                folder_lookup=folder_lookup,
            )

            if len(candidates) == 1:
                match_status = "unique_match"
                unique_matches += 1
                candidate_payloads = [_build_candidate_payload(candidates[0], file_path)]
                restore_safety = str(candidate_payloads[0].get("restore_safety") or "unsafe")
                restore_reason = str(candidate_payloads[0].get("restore_reason") or "unreadable_dimensions")
                if restore_safety == "safe":
                    safe_unique_matches += 1
                else:
                    unsafe_unique_matches += 1
            elif len(candidates) > 1:
                match_status = "ambiguous"
                ambiguous_matches += 1
                candidate_payloads = [_build_candidate_payload(candidate, file_path) for candidate in candidates]
                restore_safety = "review"
                restore_reason = "ambiguous_candidates"
            else:
                match_status = "missing"
                missing_matches += 1
                candidate_payloads = []
                restore_safety = "missing"
                restore_reason = "missing_source"

            items.append(
                {
                    "folder_id": str(folder.get("folder_id") or ""),
                    "folder_name": str(folder.get("folder_name") or ""),
                    "item_id": str(incident.get("item_id") or ""),
                    "item_name": str(incident.get("item_name") or ""),
                    "file_path": str(file_path),
                    "incident_types": list(incident.get("incident_types") or []),
                    "match_status": match_status,
                    "match_strategy": match_strategy,
                    "target_dimensions": target_dimensions,
                    "restore_safety": restore_safety,
                    "restore_reason": restore_reason,
                    "source_candidates": candidate_payloads,
                }
            )

    return {
        "generated_from": str(incident_report.get("run_root") or ""),
        "source_roots": list(source_index.get("source_roots") or []),
        "summary": {
            "affected_items": len(items),
            "unique_matches": unique_matches,
            "safe_unique_matches": safe_unique_matches,
            "unsafe_unique_matches": unsafe_unique_matches,
            "ambiguous_matches": ambiguous_matches,
            "missing_matches": missing_matches,
        },
        "items": items,
    }


def restore_from_recovery_map(
    *,
    recovery_map_path: Path,
    execute: bool = False,
    backup_root: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    payload = json.loads(recovery_map_path.read_text(encoding="utf-8"))
    items = [item for item in payload.get("items", []) if isinstance(item, dict)]
    selected = [item for item in items if str(item.get("match_status") or "") == "unique_match"]
    if limit is not None:
        selected = selected[:limit]

    planned = 0
    restored = 0
    skipped = 0
    results: list[dict[str, Any]] = []
    backup_base = backup_root or recovery_map_path.parent / "restore-backups"
    seen_targets: set[str] = set()

    for item in selected:
        candidates = item.get("source_candidates") or []
        if not candidates:
            skipped += 1
            continue
        source_path = Path(str(candidates[0].get("path") or ""))
        target_path = Path(str(item.get("file_path") or ""))
        restore_safety, restore_reason = resolve_restore_safety(
            item=item,
            source_path=source_path,
            target_path=target_path,
        )
        if restore_safety != "safe":
            skipped += 1
            results.append(
                {
                    "item_id": str(item.get("item_id") or ""),
                    "status": "unsafe_match",
                    "restore_reason": restore_reason,
                    "source_path": str(source_path),
                    "target_path": str(target_path),
                }
            )
            continue
        if not source_path.exists() or not target_path.exists():
            skipped += 1
            results.append(
                {
                    "item_id": str(item.get("item_id") or ""),
                    "status": "missing_path",
                    "source_path": str(source_path),
                    "target_path": str(target_path),
                }
            )
            continue

        target_key = str(target_path.resolve())
        if target_key in seen_targets:
            skipped += 1
            results.append(
                {
                    "item_id": str(item.get("item_id") or ""),
                    "status": "duplicate_target",
                    "source_path": str(source_path),
                    "target_path": str(target_path),
                }
            )
            continue

        seen_targets.add(target_key)
        planned += 1
        result = {
            "item_id": str(item.get("item_id") or ""),
            "source_path": str(source_path),
            "target_path": str(target_path),
            "restore_reason": restore_reason,
            "status": "planned",
        }
        if not execute:
            results.append(result)
            continue

        backup_path = backup_base / target_path.parent.name / target_path.name
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target_path, backup_path)
        shutil.copyfile(source_path, target_path)
        _refresh_eagle_sidecars(target_path)
        restored += 1
        result["status"] = "restored"
        result["backup_path"] = str(backup_path)
        results.append(result)

    return {
        "planned": planned,
        "restored": restored,
        "skipped": skipped,
        "execute": execute,
        "results": results,
    }


def write_source_index(*, source_roots: list[Path], output_path: Path) -> dict[str, Any]:
    payload = index_source_roots(source_roots)
    _write_json(output_path, payload)
    return payload


def write_recovery_map(
    *,
    incident_report_path: Path,
    output_path: Path,
    source_roots: list[Path] | None = None,
    source_index_path: Path | None = None,
) -> dict[str, Any]:
    incident_report = json.loads(incident_report_path.read_text(encoding="utf-8"))
    if source_index_path is not None:
        source_index = json.loads(source_index_path.read_text(encoding="utf-8"))
    else:
        source_index = index_source_roots(source_roots or [])
    payload = build_recovery_map(incident_report=incident_report, source_index=source_index)
    _write_json(output_path, payload)
    return payload


def assess_dimension_relation(
    *,
    source_dimensions: dict[str, int] | None,
    target_dimensions: dict[str, int] | None,
) -> tuple[str, str]:
    if source_dimensions is None or target_dimensions is None:
        return "unsafe", "unreadable_dimensions"
    source_width = int(source_dimensions["width"])
    source_height = int(source_dimensions["height"])
    target_width = int(target_dimensions["width"])
    target_height = int(target_dimensions["height"])
    if source_width == target_width and source_height > target_height:
        return "safe", "same_width_taller_source"
    if source_width == target_width and source_height == target_height:
        return "unsafe", "same_dimensions"
    if source_width < target_width or source_height < target_height:
        return "unsafe", "smaller_source"
    return "unsafe", "unexpected_dimension_relation"


def resolve_restore_safety(
    *,
    item: dict[str, Any],
    source_path: Path,
    target_path: Path,
) -> tuple[str, str]:
    restore_safety = str(item.get("restore_safety") or "")
    restore_reason = str(item.get("restore_reason") or "")
    if restore_safety and restore_reason:
        return restore_safety, restore_reason
    return assess_dimension_relation(
        source_dimensions=get_image_dimensions(source_path),
        target_dimensions=get_image_dimensions(target_path),
    )


def normalize_file_name(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name).strip().lower()
    return " ".join(normalized.split())


def _refresh_eagle_sidecars(target_path: Path) -> None:
    image = read_image(target_path)
    metadata_path = target_path.parent / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["width"] = int(image.shape[1])
        metadata["height"] = int(image.shape[0])
        metadata["resolutionWidth"] = int(image.shape[1])
        metadata["resolutionHeight"] = int(image.shape[0])
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    for thumbnail in target_path.parent.glob("*_thumbnail.*"):
        thumbnail.unlink(missing_ok=True)


def _build_candidate_payload(candidate: dict[str, Any], target_path: Path) -> dict[str, Any]:
    source_path = Path(str(candidate.get("path") or ""))
    source_dimensions = get_image_dimensions(source_path)
    target_dimensions = get_image_dimensions(target_path)
    restore_safety, restore_reason = assess_dimension_relation(
        source_dimensions=source_dimensions,
        target_dimensions=target_dimensions,
    )
    return {
        "path": str(source_path),
        "root": str(candidate.get("root") or ""),
        "file_name": str(candidate.get("file_name") or ""),
        "parent_folder_name": _entry_parent_folder_name(candidate),
        "size_bytes": int(candidate.get("size_bytes") or 0),
        "dimensions": source_dimensions,
        "restore_safety": restore_safety,
        "restore_reason": restore_reason,
    }


def _entry_parent_folder_name(entry: dict[str, Any]) -> str:
    stored = str(entry.get("parent_folder_name") or "")
    if stored:
        return stored
    path = str(entry.get("path") or "")
    if not path:
        return ""
    return Path(path).parent.name


def _resolve_source_candidates(
    *,
    file_name: str,
    folder_name: str,
    exact_lookup: dict[str, list[dict[str, Any]]],
    normalized_lookup: dict[str, list[dict[str, Any]]],
    folder_lookup: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], str]:
    exact_candidates = exact_lookup.get(file_name.lower(), [])
    if len(exact_candidates) == 1:
        return exact_candidates, "exact_file_name"
    if len(exact_candidates) > 1:
        same_folder = _filter_candidates_by_folder(exact_candidates, folder_name)
        if len(same_folder) == 1:
            return same_folder, "folder_name_candidate"
        return exact_candidates, "multiple_exact_file_name"

    normalized_candidates = normalized_lookup.get(normalize_file_name(file_name), [])
    if len(normalized_candidates) == 1:
        return normalized_candidates, "normalized_file_name"
    if len(normalized_candidates) > 1:
        same_folder = _filter_candidates_by_folder(normalized_candidates, folder_name)
        if len(same_folder) == 1:
            return same_folder, "folder_name_candidate"
        return normalized_candidates, "multiple_normalized_file_name"

    tail_token = _extract_tail_token(file_name)
    if tail_token and folder_name:
        folder_candidates = folder_lookup.get(folder_name, [])
        token_matches = [entry for entry in folder_candidates if tail_token in Path(str(entry.get("path") or "")).stem]
        if len(token_matches) == 1:
            return token_matches, "folder_tail_token"
        if len(token_matches) > 1:
            return token_matches, "multiple_folder_tail_token"

    return [], "missing_source"


def _filter_candidates_by_folder(candidates: list[dict[str, Any]], folder_name: str) -> list[dict[str, Any]]:
    if not folder_name:
        return []
    return [candidate for candidate in candidates if _entry_parent_folder_name(candidate) == folder_name]


def _extract_tail_token(file_name: str) -> str | None:
    matches = re.findall(r"(\d{8,})", Path(file_name).stem)
    if not matches:
        return None
    return matches[-1]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
