import json
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from trackingface_vl.cli import app
from trackingface_vl.image_io import write_image


def _write_image(path: Path, *, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    write_image(path, image)


def _encode_jpeg_bytes(*, size: tuple[int, int]) -> bytes:
    image = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_extract_gallery_image_urls_filters_to_direct_uploads() -> None:
    from trackingface_vl.network_recovery import extract_gallery_image_urls

    html = """
    <html>
      <head>
        <meta property="og:image" content="https://i1.wp.com/goddess247.com/wp-content/uploads/2023/08/foo-0000.jpg?w=1200&amp;ssl=1" />
      </head>
      <body>
        <img src="https://goddess247.com/wp-content/uploads/2024/12/cropped-logo.png" />
        <img src="https://goddess247.com/wp-content/uploads/2023/08/foo-0000.jpg" />
        <img src="https://goddess247.com/wp-content/uploads/2023/08/foo-0001.jpg" />
      </body>
    </html>
    """

    urls = extract_gallery_image_urls(html)

    assert urls == [
        "https://goddess247.com/wp-content/uploads/2023/08/foo-0000.jpg",
        "https://goddess247.com/wp-content/uploads/2023/08/foo-0001.jpg",
    ]


def test_select_network_image_url_prefers_tail_token_then_sequence_then_cover() -> None:
    from trackingface_vl.network_recovery import select_network_image_url

    gallery_urls = [
        "https://goddess247.com/wp-content/uploads/2023/08/foo-0000-1494870469.jpg",
        "https://goddess247.com/wp-content/uploads/2023/08/foo-0001-1684650278.jpg",
        "https://goddess247.com/wp-content/uploads/2023/08/foo-0006-1820854237.jpg",
    ]

    assert (
        select_network_image_url(
            file_name="XR Uncensored Zhao Yu Yan Baby 护士 0006 1820854237.jpg",
            folder_name="凌七七",
            gallery_urls=gallery_urls,
        )[0]
        == gallery_urls[2]
    )
    assert (
        select_network_image_url(
            file_name="Coser@过期米线线喵 Vol.112 救赎 0001.jpg",
            folder_name="过期米线线喵",
            gallery_urls=gallery_urls,
        )[0]
        == gallery_urls[1]
    )
    assert (
        select_network_image_url(
            file_name="XiaoYu语画界 Vol.1066 Xiao Man Yao Yummy.jpg",
            folder_name="XiaoYu语画界 Vol.1066 Xiao Man Yao Yummy",
            gallery_urls=gallery_urls,
        )[0]
        == gallery_urls[0]
    )


def test_build_network_recovery_map_uses_metadata_urls_and_resolves_candidates(tmp_path: Path, monkeypatch) -> None:
    from trackingface_vl.network_recovery import build_network_recovery_map

    item_dir = tmp_path / "library" / "images" / "ITEM1.info"
    damaged_path = item_dir / "XiaoYu语画界 Vol.1066 Xiao Man Yao Yummy.jpg"
    _write_image(damaged_path, size=(1200, 1227))
    (item_dir / "metadata.json").write_text(
        json.dumps({"url": "https://goddess247.com/xiaoyu-vol-1066/"}),
        encoding="utf-8",
    )

    queue_path = tmp_path / "manual-review-queue.json"
    queue_path.write_text(
        json.dumps(
            {
                "summary": {"missing_items": 1, "missing_folders": 1},
                "folders": [
                    {
                        "folder_name": "XiaoYu语画界 Vol.1066 Xiao Man Yao Yummy",
                        "missing_count": 1,
                        "items": [
                            {
                                "item_id": "ITEM1",
                                "file_path": str(damaged_path),
                                "file_name": damaged_path.name,
                                "match_strategy": "missing_source",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "trackingface_vl.network_recovery.fetch_gallery_image_urls",
        lambda url, session=None: [
            "https://goddess247.com/wp-content/uploads/2023/08/foo-0000-5326295221.jpg",
            "https://goddess247.com/wp-content/uploads/2023/08/foo-0001-3507115094.jpg",
        ],
    )

    recovery_map = build_network_recovery_map(queue_path=queue_path)

    assert recovery_map["summary"]["with_url"] == 1
    assert recovery_map["summary"]["resolved"] == 1
    item = recovery_map["items"][0]
    assert item["page_url"] == "https://goddess247.com/xiaoyu-vol-1066/"
    assert item["match_status"] == "resolved"
    assert item["match_strategy"] == "network_cover_first_image"
    assert item["candidate_url"] == "https://goddess247.com/wp-content/uploads/2023/08/foo-0000-5326295221.jpg"


def test_restore_from_network_map_downloads_and_updates_metadata(tmp_path: Path, monkeypatch) -> None:
    from trackingface_vl.network_recovery import restore_from_network_map

    item_dir = tmp_path / "library" / "images" / "ITEM1.info"
    damaged_path = item_dir / "target.jpg"
    _write_image(damaged_path, size=(1200, 1000))
    metadata_path = item_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps({"width": 1200, "height": 1000, "resolutionWidth": 1200, "resolutionHeight": 1000}),
        encoding="utf-8",
    )
    (item_dir / "target_thumbnail.png").write_bytes(b"thumb")

    recovery_map_path = tmp_path / "network-recovery-map.json"
    recovery_map_path.write_text(
        json.dumps(
            {
                "summary": {"resolved": 1, "with_url": 1, "without_url": 0, "unresolved": 0},
                "items": [
                    {
                        "item_id": "ITEM1",
                        "file_path": str(damaged_path),
                        "page_url": "https://goddess247.com/foo",
                        "match_status": "resolved",
                        "match_strategy": "network_tail_token",
                        "candidate_url": "https://goddess247.com/wp-content/uploads/2023/08/foo-0006-1820854237.jpg",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class _Response:
        def __init__(self, content: bytes) -> None:
            self.content = content

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(
        "trackingface_vl.network_recovery.requests.get",
        lambda url, timeout=30, headers=None: _Response(_encode_jpeg_bytes(size=(1200, 1800))),
    )

    result = restore_from_network_map(
        network_recovery_map_path=recovery_map_path,
        execute=True,
        backup_root=tmp_path / "network-backups",
    )

    assert result["planned"] == 1
    assert result["restored"] == 1
    restored = cv2.imread(str(damaged_path))
    assert restored.shape[:2] == (1800, 1200)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["height"] == 1800
    assert metadata["width"] == 1200
    assert not (item_dir / "target_thumbnail.png").exists()
    backups = [path for path in (tmp_path / "network-backups").rglob("*") if path.is_file()]
    assert len(backups) == 1


def test_network_recovery_commands_write_outputs(tmp_path: Path, monkeypatch) -> None:
    item_dir = tmp_path / "library" / "images" / "ITEM1.info"
    damaged_path = item_dir / "target.jpg"
    _write_image(damaged_path, size=(1200, 1000))
    (item_dir / "metadata.json").write_text(
        json.dumps({"url": "https://goddess247.com/foo"}),
        encoding="utf-8",
    )
    queue_path = tmp_path / "manual-review-queue.json"
    queue_path.write_text(
        json.dumps(
            {
                "summary": {"missing_items": 1, "missing_folders": 1},
                "folders": [
                    {
                        "folder_name": "Folder A",
                        "missing_count": 1,
                        "items": [
                            {
                                "item_id": "ITEM1",
                                "file_path": str(damaged_path),
                                "file_name": damaged_path.name,
                                "match_strategy": "missing_source",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "trackingface_vl.network_recovery.fetch_gallery_image_urls",
        lambda url, session=None: ["https://goddess247.com/wp-content/uploads/2023/08/foo-0000.jpg"],
    )

    runner = CliRunner()
    output_path = tmp_path / "network-recovery-map.json"
    result = runner.invoke(
        app,
        [
            "network-recovery-map",
            "--manual-review-path",
            str(queue_path),
            "--output-path",
            str(output_path),
        ],
    )

    assert result.exit_code == 0
    assert output_path.exists()
