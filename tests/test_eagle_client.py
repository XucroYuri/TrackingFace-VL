from pathlib import Path

import requests

from trackingface_vl.eagle_client import EagleClient


def test_build_item_query_params_for_folder_filter() -> None:
    client = EagleClient(base_url="http://localhost:41595", library_path=Path("E:/Eagle/demo.library"))

    params = client.build_item_query_params(limit=50, offset=0, folder_id="FOLDER-1")

    assert params == {"limit": 50, "offset": 0, "folders": "FOLDER-1"}


def test_resolve_asset_path_from_info_directory(tmp_path: Path) -> None:
    library_path = tmp_path / "demo.library"
    info_dir = library_path / "images" / "ITEM123.info"
    info_dir.mkdir(parents=True)
    (info_dir / "metadata.json").write_text("{}", encoding="utf-8")
    (info_dir / "preview_thumbnail.png").write_text("", encoding="utf-8")
    asset_path = info_dir / "image.jpg"
    asset_path.write_text("demo", encoding="utf-8")

    client = EagleClient(base_url="http://localhost:41595", library_path=library_path)

    resolved = client.resolve_asset_path("ITEM123")

    assert resolved == asset_path


def test_list_items_paginates_until_image_results_are_collected(tmp_path: Path, monkeypatch) -> None:
    library_path = tmp_path / "demo.library"
    client = EagleClient(base_url="http://localhost:41595", library_path=library_path)
    responses = iter(
        [
            {
                "success": True,
                "data": [
                    {
                        "id": "VIDEO1",
                        "name": "video",
                        "ext": "mp4",
                        "width": 100,
                        "height": 100,
                        "tags": [],
                        "folders": [],
                        "filePath": "video.mp4",
                    }
                ],
            },
            {
                "success": True,
                "data": [
                    {
                        "id": "IMAGE1",
                        "name": "image",
                        "ext": "jpg",
                        "width": 100,
                        "height": 100,
                        "tags": [],
                        "folders": [],
                        "filePath": "image.jpg",
                    }
                ],
            },
        ]
    )

    monkeypatch.setattr(EagleClient, "call_tool", lambda self, tool, params: next(responses))

    items = client.list_items(limit=1)

    assert len(items) == 1
    assert items[0].item_id == "IMAGE1"


def test_list_items_without_limit_collects_all_pages(tmp_path: Path, monkeypatch) -> None:
    library_path = tmp_path / "demo.library"
    client = EagleClient(base_url="http://localhost:41595", library_path=library_path)
    first_page = [
        {
            "id": f"IMAGE-{index}",
            "name": f"image-{index}",
            "ext": "jpg",
            "width": 100,
            "height": 100,
            "tags": [],
            "folders": [],
            "filePath": f"image-{index}.jpg",
        }
        for index in range(100)
    ]
    second_page = [
        {
            "id": "IMAGE-100",
            "name": "image-100",
            "ext": "jpg",
            "width": 100,
            "height": 100,
            "tags": [],
            "folders": [],
            "filePath": "image-100.jpg",
        },
        {
            "id": "IMAGE-101",
            "name": "image-101",
            "ext": "jpg",
            "width": 100,
            "height": 100,
            "tags": [],
            "folders": [],
            "filePath": "image-101.jpg",
        },
    ]
    responses = iter(
        [
            {"success": True, "data": first_page},
            {"success": True, "data": second_page},
            {"success": True, "data": []},
        ]
    )

    monkeypatch.setattr(EagleClient, "call_tool", lambda self, tool, params: next(responses))

    items = client.list_items(limit=None)

    assert len(items) == 102
    assert items[0].item_id == "IMAGE-0"
    assert items[-1].item_id == "IMAGE-101"


def test_ensure_child_folder_uses_native_folder_list(tmp_path: Path, monkeypatch) -> None:
    library_path = tmp_path / "demo.library"
    client = EagleClient(base_url="http://localhost:41595", library_path=library_path)

    monkeypatch.setattr(
        EagleClient,
        "_get",
        lambda self, path, params=None: {
            "status": "success",
            "data": [
                {
                    "id": "ROOT",
                    "name": "Parent",
                    "children": [{"id": "CHILD", "name": "No Visible Face", "children": []}],
                }
            ],
        },
    )

    folder_id = client.ensure_child_folder(parent_folder_id="ROOT", name="No Visible Face")

    assert folder_id == "CHILD"


def test_add_tags_merges_existing_tags_before_native_update(tmp_path: Path, monkeypatch) -> None:
    library_path = tmp_path / "demo.library"
    client = EagleClient(base_url="http://localhost:41595", library_path=library_path)
    updates: list[tuple[str, dict[str, object]]] = []

    monkeypatch.setattr(EagleClient, "get_item_info", lambda self, item_id: {"id": item_id, "tags": ["existing", "face:clear"]})
    monkeypatch.setattr(EagleClient, "_post", lambda self, path, body: updates.append((path, body)) or {"status": "success", "data": body})

    client.add_tags(ids=["ITEM1"], tags=["face:clear", "decision:keep"])

    assert updates == [
        (
            "/api/item/update",
            {"id": "ITEM1", "tags": ["existing", "face:clear", "decision:keep"]},
        )
    ]


def test_add_to_folder_verifies_membership_after_tool_timeout(tmp_path: Path, monkeypatch) -> None:
    library_path = tmp_path / "demo.library"
    client = EagleClient(
        base_url="http://localhost:41595",
        library_path=library_path,
        folder_operation_timeout_seconds=0.01,
        folder_operation_verify_seconds=1.0,
        folder_operation_poll_interval=0.0,
    )
    states = iter(
        [
            {"id": "ITEM1", "folders": ["ROOT"]},
            {"id": "ITEM1", "folders": ["ROOT", "ARCHIVE"]},
        ]
    )

    def raise_timeout(self, tool: str, params: dict[str, object], *, timeout_seconds: float | None = None, retry_count: int | None = None):
        raise requests.exceptions.ReadTimeout("tool call timed out")

    monkeypatch.setattr(EagleClient, "call_tool", raise_timeout)
    monkeypatch.setattr(EagleClient, "get_item_info", lambda self, item_id: next(states))

    client.add_to_folder(ids=["ITEM1"], folder_id="ARCHIVE")


def test_remove_from_folder_verifies_membership_after_tool_timeout(tmp_path: Path, monkeypatch) -> None:
    library_path = tmp_path / "demo.library"
    client = EagleClient(
        base_url="http://localhost:41595",
        library_path=library_path,
        folder_operation_timeout_seconds=0.01,
        folder_operation_verify_seconds=1.0,
        folder_operation_poll_interval=0.0,
    )
    states = iter(
        [
            {"id": "ITEM1", "folders": ["ROOT", "ARCHIVE"]},
            {"id": "ITEM1", "folders": ["ARCHIVE"]},
        ]
    )

    def raise_timeout(self, tool: str, params: dict[str, object], *, timeout_seconds: float | None = None, retry_count: int | None = None):
        raise requests.exceptions.ReadTimeout("tool call timed out")

    monkeypatch.setattr(EagleClient, "call_tool", raise_timeout)
    monkeypatch.setattr(EagleClient, "get_item_info", lambda self, item_id: next(states))

    client.remove_from_folder(ids=["ITEM1"], folder_id="ROOT")


def test_list_folders_uses_native_folder_list(tmp_path: Path, monkeypatch) -> None:
    library_path = tmp_path / "demo.library"
    client = EagleClient(base_url="http://localhost:41595", library_path=library_path)

    monkeypatch.setattr(
        EagleClient,
        "_get",
        lambda self, path, params=None: {"status": "success", "data": [{"id": "ROOT", "name": "Character reference", "children": []}]},
    )

    payload = client.list_folders()

    assert payload == [{"id": "ROOT", "name": "Character reference", "children": []}]


def test_count_items_uses_item_count_tool(tmp_path: Path, monkeypatch) -> None:
    library_path = tmp_path / "demo.library"
    client = EagleClient(base_url="http://localhost:41595", library_path=library_path)

    monkeypatch.setattr(
        EagleClient,
        "call_tool",
        lambda self, tool, params, **kwargs: {"success": True, "data": {"count": 12}},
    )

    count = client.count_items("ROOT")

    assert count == 12
