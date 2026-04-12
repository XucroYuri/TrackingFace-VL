from pathlib import Path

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
