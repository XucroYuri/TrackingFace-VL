from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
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
    timeout_seconds: float = 30.0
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

    def call_tool(self, tool: str, params: dict[str, object]) -> dict[str, Any]:
        response = self._session.post(
            f"{self.tool_server_url}/api/tools/call",
            json={"tool": tool, "params": params},
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("success", False):
            raise RuntimeError(f"Eagle tool call failed for {tool}: {payload}")
        return payload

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
        payload = self.call_tool("folder_get", {"getAllHierarchy": True, "fullDetails": True})
        for folder in payload.get("data", []):
            if str(folder.get("name")) == name and str(folder.get("parent") or folder.get("parentId") or "") == parent_folder_id:
                return str(folder["id"])

        created = self.call_tool(
            "folder_create",
            {
                "parentId": parent_folder_id,
                "folders": [{"name": name}],
            },
        )
        data = created.get("data", [])
        if not data:
            raise RuntimeError(f"Failed to create Eagle folder {name}")
        return str(data[0]["id"])

    def add_tags(self, *, ids: list[str], tags: list[str]) -> None:
        if not ids or not tags:
            return
        self.call_tool("item_add_tags", {"ids": ids, "tags": tags})

    def add_to_folder(self, *, ids: list[str], folder_id: str) -> None:
        if not ids:
            return
        self.call_tool("item_add_to_folders", {"ids": ids, "folders": [folder_id]})

    def remove_from_folder(self, *, ids: list[str], folder_id: str) -> None:
        if not ids:
            return
        self.call_tool("item_remove_from_folders", {"ids": ids, "folders": [folder_id]})

    def update_annotation(self, *, item_id: str, annotation: str) -> None:
        if not annotation:
            return
        self.call_tool(
            "item_update",
            {
                "items": [
                    {
                        "id": item_id,
                        "annotation": annotation,
                    }
                ]
            },
        )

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
