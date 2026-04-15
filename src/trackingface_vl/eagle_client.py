from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

import requests

from trackingface_vl.models import EagleItem


SUPPORTED_IMAGE_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp",
    "bmp",
    "tif",
    "tiff",
    "gif",
}


@dataclass(slots=True)
class EagleClient:
    base_url: str
    library_path: Path
    tool_server_url: str = "http://127.0.0.1:41596"
    timeout_seconds: float = 120.0
    retry_count: int = 3
    folder_operation_timeout_seconds: float = 15.0
    folder_operation_verify_seconds: float = 180.0
    folder_operation_poll_interval: float = 1.0
    _session: requests.Session = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._session = requests.Session()
        self._session.trust_env = False

    def build_item_query_params(self, *, limit: int, offset: int, folder_id: str | None) -> dict[str, object]:
        params: dict[str, object] = {"limit": limit, "offset": offset}
        if folder_id:
            params["folders"] = folder_id
        return params

    def get_app_info(self) -> dict[str, Any]:
        tool_payload = self.call_tool("get_app_info", {})
        return tool_payload

    def list_folders(self) -> list[dict[str, Any]]:
        payload = self._get("/api/folder/list")
        return payload.get("data", [])

    def count_items(self, folder_id: str) -> int:
        payload = self.call_tool("item_count", {"folders": [folder_id]})
        return int(payload.get("data", {}).get("count", 0))

    def list_items(self, *, limit: int = 100, offset: int = 0, folder_id: str | None = None) -> list[EagleItem]:
        items: list[EagleItem] = []
        current_offset = offset
        target_limit = max(limit, 0)
        page_size = min(max(limit, 1), 100) if limit else 100

        while target_limit == 0 or len(items) < target_limit:
            params: dict[str, object] = {"limit": page_size, "offset": current_offset, "fullDetails": True}
            if folder_id:
                params["folders"] = [folder_id]
            payload = self.call_tool("item_get", params)
            batch = payload.get("data", [])
            if not batch:
                break

            for raw_item in batch:
                ext = str(raw_item.get("ext") or "").lower()
                if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                item_id = str(raw_item["id"])
                candidate_path = self.resolve_asset_path(item_id)
                resolved_path = str(candidate_path) if candidate_path else raw_item.get("filePath")
                resolved_name = candidate_path.stem if candidate_path else str(raw_item.get("name") or item_id)
                items.append(
                    EagleItem(
                        item_id=item_id,
                        name=resolved_name,
                        ext=ext,
                        width=int(raw_item.get("width") or 0),
                        height=int(raw_item.get("height") or 0),
                        tags=[str(tag) for tag in raw_item.get("tags", [])],
                        folders=[str(folder) for folder in raw_item.get("folders", [])],
                        file_path=str(resolved_path) if resolved_path else None,
                    )
                )
                if target_limit and len(items) >= target_limit:
                    return items[:target_limit]

            current_offset += len(batch)
        return items

    def call_tool(
        self,
        tool: str,
        params: dict[str, object],
        *,
        timeout_seconds: float | None = None,
        retry_count: int | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        total_retries = self.retry_count if retry_count is None else retry_count
        for attempt in range(1, total_retries + 1):
            try:
                response = self._session.post(
                    f"{self.tool_server_url}/api/tools/call",
                    json={"tool": tool, "params": params},
                    timeout=timeout,
                )
                response.raise_for_status()
                payload = response.json()
                if not payload.get("success", False):
                    raise RuntimeError(f"Eagle tool call failed for {tool}: {payload}")
                return payload
            except (requests.exceptions.RequestException, RuntimeError) as exc:
                last_error = exc
                if attempt >= total_retries:
                    break
                time.sleep(float(attempt))
        assert last_error is not None
        raise last_error

    def resolve_info_dir(self, item_id: str) -> Path:
        return self.library_path / "images" / f"{item_id}.info"

    def resolve_asset_path(self, item_id: str) -> Path | None:
        info_dir = self.resolve_info_dir(item_id)
        if not info_dir.exists():
            return None

        candidates = sorted(path for path in info_dir.iterdir() if path.is_file())
        for path in candidates:
            if path.name == "metadata.json":
                continue
            if path.stem.endswith("_thumbnail"):
                continue
            return path
        return None

    def ensure_child_folder(self, *, parent_folder_id: str, name: str) -> str:
        payload = self._get("/api/folder/list")
        for folder in _walk_folders(payload.get("data", []), parent_id=None):
            if folder["name"] == name and folder["parent_id"] == parent_folder_id:
                return folder["id"]

        created = self._post(
            "/api/folder/create",
            {
                "folderName": name,
                "parent": parent_folder_id,
            },
        )
        data = created.get("data", {})
        folder_id = str(data.get("id") or "")
        if not folder_id:
            raise RuntimeError(f"Failed to create Eagle folder {name}")
        return folder_id

    def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
        if not ids or not tags:
            return
        for item_id in ids:
            info = self.get_item_info(item_id)
            current_tags = [str(tag) for tag in info.get("tags", [])]
            merged_tags = _unique_preserve_order(current_tags + tags)
            if merged_tags == current_tags:
                continue
            self._post("/api/item/update", {"id": item_id, "tags": merged_tags})

    def add_to_folder(self, *, ids: list[str], folder_id: str) -> None:
        if not ids:
            return
        for item_id in ids:
            self._mutate_folder_membership(item_id=item_id, folder_id=folder_id, should_have=True)

    def remove_from_folder(self, *, ids: list[str], folder_id: str) -> None:
        if not ids:
            return
        for item_id in ids:
            self._mutate_folder_membership(item_id=item_id, folder_id=folder_id, should_have=False)

    def update_annotation(self, *, item_id: str, annotation: str) -> None:
        if not annotation:
            return
        self._post(
            "/api/item/update",
            {
                "id": item_id,
                "annotation": annotation,
            },
        )

    def update_annotations(self, *, items: list[dict[str, str]]) -> None:
        if not items:
            return
        for item in items:
            self.update_annotation(item_id=str(item["id"]), annotation=str(item["annotation"]))

    def refresh_thumbnail(self, *, item_id: str) -> None:
        self._post("/api/item/refreshThumbnail", {"id": item_id})

    def move_to_trash(self, *, ids: list[str]) -> None:
        if not ids:
            return
        self._post("/api/item/moveToTrash", {"itemIds": ids})

    def get_item_info(self, item_id: str) -> dict[str, Any]:
        payload = self._get("/api/item/info", params={"id": item_id})
        return payload.get("data", {})

    def _get(self, path: str, *, params: dict[str, object] | None = None) -> dict[str, Any]:
        response = self._session.get(
            f"{self.base_url}{path}",
            params=params,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"Eagle API request failed for {path}: {payload}")
        return payload

    def _post(self, path: str, body: dict[str, object]) -> dict[str, Any]:
        response = self._session.post(
            f"{self.base_url}{path}",
            json=body,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"Eagle API request failed for {path}: {payload}")
        return payload

    def _mutate_folder_membership(self, *, item_id: str, folder_id: str, should_have: bool) -> None:
        tool = "item_add_to_folders" if should_have else "item_remove_from_folders"
        try:
            self.call_tool(
                tool,
                {"ids": [item_id], "folders": [folder_id]},
                timeout_seconds=self.folder_operation_timeout_seconds,
                retry_count=1,
            )
        except requests.exceptions.ReadTimeout:
            pass
        self._wait_for_folder_membership(item_id=item_id, folder_id=folder_id, should_have=should_have)

    def _wait_for_folder_membership(self, *, item_id: str, folder_id: str, should_have: bool) -> None:
        deadline = time.monotonic() + self.folder_operation_verify_seconds
        while time.monotonic() < deadline:
            info = self.get_item_info(item_id)
            folders = {str(folder) for folder in info.get("folders", [])}
            if (folder_id in folders) == should_have:
                return
            time.sleep(self.folder_operation_poll_interval)
        raise TimeoutError(
            f"Timed out waiting for item {item_id} folder membership "
            f"{'addition' if should_have else 'removal'} for {folder_id}"
        )


def _chunked(items: list[Any], *, size: int) -> list[list[Any]]:
    return [items[index:index + size] for index in range(0, len(items), size)]


def _unique_preserve_order(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _walk_folders(nodes: list[dict[str, Any]], *, parent_id: str | None) -> list[dict[str, str | None]]:
    rows: list[dict[str, str | None]] = []
    for node in nodes:
        node_id = str(node.get("id") or "")
        rows.append(
            {
                "id": node_id,
                "name": str(node.get("name") or ""),
                "parent_id": parent_id,
            }
        )
        rows.extend(_walk_folders(node.get("children", []), parent_id=node_id))
    return rows
