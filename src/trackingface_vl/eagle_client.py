from __future__ import annotations

from dataclasses import dataclass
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
    timeout_seconds: float = 30.0

    def build_item_query_params(self, *, limit: int, offset: int, folder_id: str | None) -> dict[str, object]:
        params: dict[str, object] = {"limit": limit, "offset": offset}
        if folder_id:
            params["folders"] = folder_id
        return params

    def get_app_info(self) -> dict[str, Any]:
        return self._get("/api/application/info")

    def list_items(self, *, limit: int = 100, offset: int = 0, folder_id: str | None = None) -> list[EagleItem]:
        payload = self._get("/api/item/list", params=self.build_item_query_params(limit=limit, offset=offset, folder_id=folder_id))
        items: list[EagleItem] = []
        for raw_item in payload.get("data", []):
            ext = str(raw_item.get("ext") or "").lower()
            if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            item_id = str(raw_item["id"])
            items.append(
                EagleItem(
                    item_id=item_id,
                    name=str(raw_item.get("name") or item_id),
                    ext=ext,
                    width=int(raw_item.get("width") or 0),
                    height=int(raw_item.get("height") or 0),
                    tags=[str(tag) for tag in raw_item.get("tags", [])],
                    folders=[str(folder) for folder in raw_item.get("folders", [])],
                    file_path=str(self.resolve_asset_path(item_id)) if self.resolve_asset_path(item_id) else None,
                )
            )
        return items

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

    def _get(self, path: str, *, params: dict[str, object] | None = None) -> dict[str, Any]:
        response = requests.get(
            f"{self.base_url}{path}",
            params=params,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"Eagle API request failed for {path}: {payload}")
        return payload
