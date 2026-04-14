from __future__ import annotations

import json
import re
import shutil
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

from trackingface_vl.artifact_metadata import build_artifact_metadata, compact_mapping
from trackingface_vl.recovery_sources import _refresh_eagle_sidecars, assess_dimension_relation


UPLOAD_URL_RE = re.compile(
    r"https://goddess247\.com/wp-content/uploads/[^\"'\s>]+(?:jpg|jpeg|png)",
    flags=re.IGNORECASE,
)


def extract_gallery_image_urls(html: str) -> list[str]:
    urls: list[str] = []
    for match in UPLOAD_URL_RE.findall(unescape(html)):
        if "cropped-logo" in match.lower():
            continue
        if match not in urls:
            urls.append(match)
    return urls


def fetch_gallery_image_urls(page_url: str, session: requests.Session | None = None) -> list[str]:
    requester = session or requests
    response = requester.get(page_url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    return extract_gallery_image_urls(response.text)


def select_network_image_url(*, file_name: str, folder_name: str, gallery_urls: list[str]) -> tuple[str | None, str]:
    tail_token = _extract_tail_token(file_name)
    if tail_token:
        token_matches = [url for url in gallery_urls if tail_token in Path(urlparse(url).path).stem]
        if len(token_matches) == 1:
            return token_matches[0], "network_tail_token"

    sequence = _extract_target_sequence(file_name)
    if sequence is not None:
        sequence_matches = [
            url
            for url in gallery_urls
            if _extract_gallery_sequence(Path(urlparse(url).path).name) == sequence
        ]
        if len(sequence_matches) == 1:
            strategy = "network_cover_first_image" if sequence == 0 else "network_sequence"
            return sequence_matches[0], strategy

    return None, "network_unresolved"


def build_network_recovery_map(*, queue_path: Path) -> dict[str, Any]:
    payload = json.loads(queue_path.read_text(encoding="utf-8"))
    session = requests.Session()
    gallery_cache: dict[str, list[str]] = {}
    items: list[dict[str, Any]] = []
    with_url = 0
    without_url = 0
    resolved = 0
    unresolved = 0

    for entry in _iter_network_queue_entries(payload):
        file_path = Path(str(entry.get("file_path") or ""))
        metadata_path = file_path.parent / "metadata.json"
        page_url = _read_metadata_url(metadata_path)
        file_name = str(entry.get("file_name") or file_path.name)
        folder_name = str(entry.get("folder_name") or "")
        item_id = str(entry.get("item_id") or "")
        target_dimensions = _get_image_dimensions(file_path)
        if not page_url:
            without_url += 1
            items.append(
                {
                    "item_id": item_id,
                    "folder_name": folder_name,
                    "file_path": str(file_path),
                    "file_name": file_name,
                    "page_url": "",
                    "match_status": "missing_page_url",
                    "match_strategy": "missing_page_url",
                    "target_dimensions": target_dimensions,
                    "candidate_url": "",
                }
            )
            continue

        with_url += 1
        gallery_urls = gallery_cache.get(page_url)
        if gallery_urls is None:
            try:
                gallery_urls = fetch_gallery_image_urls(page_url, session=session)
            except Exception as exc:
                unresolved += 1
                items.append(
                    {
                        "item_id": item_id,
                        "folder_name": folder_name,
                        "file_path": str(file_path),
                        "file_name": file_name,
                        "page_url": page_url,
                        "match_status": "unresolved",
                        "match_strategy": "page_fetch_error",
                        "target_dimensions": target_dimensions,
                        "candidate_url": "",
                        "error": str(exc),
                    }
                )
                continue
            gallery_cache[page_url] = gallery_urls
        candidate_url, strategy = select_network_image_url(
            file_name=file_name,
            folder_name=folder_name,
            gallery_urls=gallery_urls,
        )
        if candidate_url:
            match_status = "resolved"
            resolved += 1
        else:
            match_status = "unresolved"
            unresolved += 1

        items.append(
            {
                "item_id": item_id,
                "folder_name": folder_name,
                "file_path": str(file_path),
                "file_name": file_name,
                "page_url": page_url,
                "match_status": match_status,
                "match_strategy": strategy,
                "target_dimensions": target_dimensions,
                "candidate_url": candidate_url or "",
            }
        )

    return {
        **build_artifact_metadata(
            prefix="network-recovery-map",
            provenance=compact_mapping(
                {
                    "source_queue_run_id": str(payload.get("run_id") or "") or None,
                    "source_queue_generated_at": str(payload.get("generated_at") or "") or None,
                    "source_queue_schema_version": str(payload.get("schema_version") or "") or None,
                }
            ),
        ),
        "summary": {
            "items": len(items),
            "with_url": with_url,
            "without_url": without_url,
            "resolved": resolved,
            "unresolved": unresolved,
        },
        "items": items,
    }


def _iter_network_queue_entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if isinstance(payload.get("cases"), list):
        for case in payload.get("cases", []):
            if not isinstance(case, dict):
                continue
            source = str(case.get("source") or "")
            has_local = isinstance(case.get("local"), dict)
            if source not in {"local", "local+network"} and not has_local:
                continue
            if str(case.get("recommended_action") or "") not in {"try_network_recovery", "manual_review"}:
                continue
            entries.append(case)
        return entries

    for folder in payload.get("folders", []):
        if not isinstance(folder, dict):
            continue
        folder_name = str(folder.get("folder_name") or "")
        for item in folder.get("items", []):
            if not isinstance(item, dict):
                continue
            entries.append(
                {
                    **item,
                    "folder_name": folder_name,
                }
            )
    return entries


def write_network_recovery_map(*, queue_path: Path, output_path: Path) -> dict[str, Any]:
    payload = build_network_recovery_map(queue_path=queue_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def restore_from_network_map(
    *,
    network_recovery_map_path: Path,
    execute: bool = False,
    backup_root: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    payload = json.loads(network_recovery_map_path.read_text(encoding="utf-8"))
    items = [item for item in payload.get("items", []) if isinstance(item, dict)]
    selected = [item for item in items if str(item.get("match_status") or "") == "resolved"]
    if limit is not None:
        selected = selected[:limit]

    backup_base = backup_root or network_recovery_map_path.parent / "network-restore-backups"
    seen_targets: set[str] = set()
    planned = 0
    restored = 0
    skipped = 0
    results: list[dict[str, Any]] = []

    for item in selected:
        target_path = Path(str(item.get("file_path") or ""))
        candidate_url = str(item.get("candidate_url") or "")
        if not target_path.exists() or not candidate_url:
            skipped += 1
            results.append(
                {
                    "item_id": str(item.get("item_id") or ""),
                    "status": "missing_path_or_url",
                    "target_path": str(target_path),
                    "candidate_url": candidate_url,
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
                    "target_path": str(target_path),
                    "candidate_url": candidate_url,
                }
            )
            continue
        seen_targets.add(target_key)

        target_dimensions = _get_image_dimensions(target_path)
        try:
            source_image = _download_image(candidate_url)
        except Exception as exc:
            skipped += 1
            results.append(
                {
                    "item_id": str(item.get("item_id") or ""),
                    "status": "download_failed",
                    "error": str(exc),
                    "target_path": str(target_path),
                    "candidate_url": candidate_url,
                }
            )
            continue
        source_dimensions = {"width": int(source_image.shape[1]), "height": int(source_image.shape[0])}
        restore_safety, restore_reason = assess_dimension_relation(
            source_dimensions=source_dimensions,
            target_dimensions=target_dimensions,
        )
        if restore_safety != "safe":
            skipped += 1
            results.append(
                {
                    "item_id": str(item.get("item_id") or ""),
                    "status": "unsafe_match",
                    "restore_reason": restore_reason,
                    "target_path": str(target_path),
                    "candidate_url": candidate_url,
                }
            )
            continue

        planned += 1
        result = {
            "item_id": str(item.get("item_id") or ""),
            "status": "planned",
            "target_path": str(target_path),
            "candidate_url": candidate_url,
            "restore_reason": restore_reason,
        }
        if not execute:
            results.append(result)
            continue

        try:
            backup_path = backup_base / target_path.parent.name / target_path.name
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target_path, backup_path)
            _write_downloaded_image(target_path, source_image)
            _refresh_eagle_sidecars(target_path)
        except Exception as exc:
            skipped += 1
            result["status"] = "restore_failed"
            result["error"] = str(exc)
            results.append(result)
            continue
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


def _read_metadata_url(metadata_path: Path) -> str:
    if not metadata_path.exists():
        return ""
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    return str(data.get("url") or "")


def _extract_tail_token(file_name: str) -> str | None:
    matches = re.findall(r"(\d{8,})", Path(file_name).stem)
    if not matches:
        return None
    return matches[-1]


def _extract_target_sequence(file_name: str) -> int | None:
    stem = Path(file_name).stem
    tail = re.search(r"(?:^|[ _-])(\d{1,4})(?:\s+\d{8,})?$", stem)
    if tail:
        return int(tail.group(1))
    if re.search(r"\(\d+P\)$", stem, flags=re.IGNORECASE):
        return 0
    return 0 if _extract_tail_token(file_name) is None else None


def _extract_gallery_sequence(file_name: str) -> int | None:
    stem = Path(file_name).stem
    match = re.search(r"-(\d{1,4})(?:-\d{8,})?$", stem)
    if not match:
        return None
    return int(match.group(1))


def _download_image(url: str) -> np.ndarray:
    response = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    data = np.frombuffer(response.content, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode downloaded image from {url}")
    return image


def _write_downloaded_image(path: Path, image: np.ndarray) -> None:
    suffix = path.suffix.lower() or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"Unable to encode image for {path}")
    encoded.tofile(path)


def _get_image_dimensions(path: Path) -> dict[str, int] | None:
    if not path.exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return {"width": int(image.shape[1]), "height": int(image.shape[0])}
