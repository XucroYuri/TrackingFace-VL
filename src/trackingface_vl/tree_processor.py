from __future__ import annotations

import json
import gc
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from trackingface_vl.config import AppConfig
from trackingface_vl.manifest import load_run_manifest
from trackingface_vl.pipeline import analyze_eagle_items, apply_manifest, build_eagle_client


ARCHIVE_FOLDER_NAMES = {
    "No Visible Face",
    "Face Occluded",
    "Needs Review",
    "Heavy Watermark",
    "Clear Face",
}

COMPLETED_SKIP_STATUSES = {
    "completed",
    "completed_safe",
    "affected_completed",
}


@dataclass(slots=True)
class FolderTarget:
    folder_id: str
    folder_name: str
    parent_folder_id: str | None
    item_count: int


def discover_processing_folders(
    *,
    folder_tree: list[dict[str, Any]],
    root_folder_id: str,
    count_items: Callable[[str], int],
    has_processable_items: Callable[[str], bool] | None = None,
) -> list[FolderTarget]:
    root_node = _find_folder(folder_tree, root_folder_id)
    if root_node is None:
        return []

    targets: list[FolderTarget] = []
    for child in root_node.get("children", []):
        targets.extend(
            _discover_from_node(
                child,
                parent_folder_id=root_folder_id,
                count_items=count_items,
                has_processable_items=has_processable_items,
            )
        )
    return targets


def load_tree_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"folders": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_tree_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def merge_tree_state(state: dict[str, Any], targets: list[FolderTarget]) -> dict[str, Any]:
    folders = state.setdefault("folders", {})
    for target in targets:
        entry = folders.get(target.folder_id)
        if entry is None:
            folders[target.folder_id] = {
                **asdict(target),
                "status": "pending",
                "manifest_path": None,
                "error": None,
            }
            continue
        entry["folder_id"] = target.folder_id
        entry["folder_name"] = target.folder_name
        entry["parent_folder_id"] = target.parent_folder_id
        entry["item_count"] = target.item_count
        entry.setdefault("status", "pending")
        entry.setdefault("manifest_path", None)
        entry.setdefault("error", None)
    return state


def process_tree(
    *,
    config: AppConfig,
    root_folder_id: str,
    output_root: Path,
    folder_ids: list[str] | None = None,
    limit_folders: int | None = None,
    crop_assets: bool = False,
    allow_warnings: bool = False,
    eagle_client: Any | None = None,
    analyze_fn: Callable[..., Path] = analyze_eagle_items,
    apply_fn: Callable[..., dict[str, object]] = apply_manifest,
    health_check: Callable[[], None] | None = None,
    health_check_retry_attempts: int = 3,
    health_check_retry_delay_seconds: float = 2.0,
    cooldown_seconds: float = 0.0,
    release_resources: bool = True,
    release_resources_fn: Callable[[], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, object]:
    client = eagle_client or build_eagle_client(config)
    has_processable_items: Callable[[str], bool] | None = None
    if hasattr(client, "list_items"):
        has_processable_items = lambda folder_id: bool(client.list_items(limit=1, folder_id=folder_id))
    targets = discover_processing_folders(
        folder_tree=client.list_folders(),
        root_folder_id=root_folder_id,
        count_items=client.count_items,
        has_processable_items=has_processable_items,
    )
    if folder_ids:
        selected = set(folder_ids)
        targets = [target for target in targets if target.folder_id in selected]
    if limit_folders is not None:
        targets = targets[:limit_folders]

    state_path = output_root / "state.json"
    state = load_tree_state(state_path)
    state["root_folder_id"] = root_folder_id
    state = merge_tree_state(state, targets)
    save_tree_state(state_path, state)
    check = health_check or (lambda: _default_health_check(client))
    release_fn = release_resources_fn or _release_runtime_resources

    completed = 0
    failed = 0
    processed_items = 0
    cache_hits = 0
    cache_misses = 0
    for target in targets:
        entry = state["folders"][target.folder_id]
        if entry.get("status") in COMPLETED_SKIP_STATUSES:
            continue
        entry["status"] = "running"
        entry["error"] = None
        save_tree_state(state_path, state)
        try:
            _run_health_check(
                check,
                retry_attempts=health_check_retry_attempts,
                retry_delay_seconds=health_check_retry_delay_seconds,
            )
            manifest_path = analyze_fn(
                config=config,
                output_root=output_root / "folders" / target.folder_id,
                root_folder_id=target.folder_id,
            )
            apply_fn(
                config=config,
                manifest_path=manifest_path,
                crop_assets=crop_assets,
                allow_warnings=allow_warnings,
            )
            manifest_summary = _load_manifest_summary(manifest_path)
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            save_tree_state(state_path, state)
            failed += 1
            if release_resources:
                release_fn()
            if cooldown_seconds > 0:
                sleep_fn(cooldown_seconds)
            continue

        entry["status"] = "completed"
        entry["manifest_path"] = str(manifest_path)
        save_tree_state(state_path, state)
        completed += 1
        processed_items += int(manifest_summary.get("total") or 0)
        cache_hits += int(manifest_summary.get("cache_hits") or 0)
        cache_misses += int(manifest_summary.get("cache_misses") or 0)
        if release_resources:
            release_fn()
        if cooldown_seconds > 0:
            sleep_fn(cooldown_seconds)

    return {
        "total": len(targets),
        "completed": completed,
        "failed": failed,
        "processed_items": processed_items,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "state_path": str(state_path),
    }


def _discover_from_node(
    node: dict[str, Any],
    *,
    parent_folder_id: str | None,
    count_items: Callable[[str], int],
    has_processable_items: Callable[[str], bool] | None,
) -> list[FolderTarget]:
    name = str(node.get("name") or "")
    if name in ARCHIVE_FOLDER_NAMES:
        return []

    folder_id = str(node.get("id") or "")
    children = node.get("children", [])
    item_count = int(count_items(folder_id))
    if item_count > 0 and (has_processable_items is None or has_processable_items(folder_id)):
        return [
            FolderTarget(
                folder_id=folder_id,
                folder_name=name,
                parent_folder_id=parent_folder_id,
                item_count=item_count,
            )
        ]

    targets: list[FolderTarget] = []
    for child in children:
        targets.extend(
            _discover_from_node(
                child,
                parent_folder_id=folder_id,
                count_items=count_items,
                has_processable_items=has_processable_items,
            )
        )
    return targets


def _find_folder(nodes: list[dict[str, Any]], folder_id: str) -> dict[str, Any] | None:
    for node in nodes:
        if str(node.get("id") or "") == folder_id:
            return node
        child_match = _find_folder(node.get("children", []), folder_id)
        if child_match is not None:
            return child_match
    return None


def _run_health_check(
    check: Callable[[], None],
    *,
    retry_attempts: int,
    retry_delay_seconds: float,
) -> None:
    last_error: Exception | None = None
    for attempt in range(1, max(1, retry_attempts) + 1):
        try:
            check()
            return
        except Exception as exc:
            last_error = exc
            if attempt >= max(1, retry_attempts):
                break
            time.sleep(max(0.0, retry_delay_seconds))
    assert last_error is not None
    raise last_error


def _default_health_check(client: Any) -> None:
    client.get_app_info()
    client.list_folders()


def _load_manifest_summary(path: Path) -> dict[str, object]:
    payload = load_run_manifest(path)
    summary = payload.get("summary")
    if isinstance(summary, dict):
        return summary
    return {}


def _release_runtime_resources() -> None:
    gc.collect()
    try:
        import torch  # type: ignore
    except Exception:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        return
