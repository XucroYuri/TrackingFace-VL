from pathlib import Path

import cv2
import numpy as np

from trackingface_vl.models import AnalysisRecord, EagleItem, FaceFinding, WatermarkFinding


def _write_image(path: Path) -> None:
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _item(item_id: str, image_path: Path) -> EagleItem:
    return EagleItem(
        item_id=item_id,
        name=item_id.lower(),
        ext="jpg",
        width=64,
        height=64,
        tags=[],
        folders=["ROOT"],
        file_path=str(image_path),
    )


def _record(
    *,
    item: EagleItem,
    has_person: bool,
    face_count: int,
    face_visible: bool,
    face_occluded: bool,
    watermark_status: str = "none",
    crop_bounds: dict[str, int] | None = None,
) -> AnalysisRecord:
    return AnalysisRecord(
        item_id=item.item_id,
        item_name=item.name,
        file_path=str(item.file_path),
        watermark=WatermarkFinding(status=watermark_status, crop_bounds=crop_bounds),
        face=FaceFinding(face_count=face_count, face_visible=face_visible, face_occluded=face_occluded),
        has_person=has_person,
        content_summary="",
        body_description="",
        source_folder_ids=["ROOT"],
    )


def test_cleanup_deletes_invalid_items_before_any_crop(monkeypatch, tmp_path: Path) -> None:
    from trackingface_vl.folder_cleanup import cleanup_eagle_folder

    keep_path = tmp_path / "keep.jpg"
    no_person_path = tmp_path / "no-person.jpg"
    multi_path = tmp_path / "multi.jpg"
    no_face_path = tmp_path / "no-face.jpg"
    for path in (keep_path, no_person_path, multi_path, no_face_path):
        _write_image(path)

    keep_item = _item("KEEP_WITH_WATERMARK", keep_path)
    no_person_item = _item("NO_PERSON", no_person_path)
    multi_item = _item("MULTI_FACE", multi_path)
    no_face_item = _item("NO_FACE", no_face_path)
    items = [no_person_item, multi_item, no_face_item, keep_item]

    analysis_map = {
        "NO_PERSON": _record(item=no_person_item, has_person=False, face_count=0, face_visible=False, face_occluded=False),
        "MULTI_FACE": _record(item=multi_item, has_person=True, face_count=2, face_visible=True, face_occluded=False),
        "NO_FACE": _record(item=no_face_item, has_person=True, face_count=1, face_visible=False, face_occluded=True),
        "KEEP_WITH_WATERMARK": _record(
            item=keep_item,
            has_person=True,
            face_count=1,
            face_visible=True,
            face_occluded=False,
            watermark_status="crop",
            crop_bounds={"x1": 0, "y1": 0, "x2": 64, "y2": 58},
        ),
    }

    crop_calls: list[str] = []
    trash_calls: list[str] = []

    class DummyEagleClient:
        def list_items(self, *, limit: int = 100, offset: int = 0, folder_id: str | None = None):
            return list(items)

        def move_to_trash(self, *, ids: list[str]) -> None:
            trash_calls.extend(ids)

        def refresh_thumbnail(self, *, item_id: str) -> None:
            return None

    monkeypatch.setattr(
        "trackingface_vl.folder_cleanup.analyze_cleanup_item",
        lambda item, *, face_analyzer: analysis_map[item.item_id],
    )
    monkeypatch.setattr(
        "trackingface_vl.folder_cleanup.apply_crop_to_asset",
        lambda file_path, crop_bounds: crop_calls.append(Path(file_path).stem.upper()),
    )

    summary = cleanup_eagle_folder(
        eagle_client=DummyEagleClient(),
        root_folder_id="ROOT",
        output_root=tmp_path / "run",
        face_analyzer=object(),
        vlm_client=object(),
    )

    assert trash_calls == ["NO_PERSON", "MULTI_FACE", "NO_FACE"]
    assert crop_calls == ["KEEP"]
    assert summary["trashed"] == 3
    assert summary["cropped"] == 1
    assert summary["kept"] == 1


def test_cleanup_rechecks_cropped_image_and_trashes_invalid_result(monkeypatch, tmp_path: Path) -> None:
    from trackingface_vl.folder_cleanup import cleanup_eagle_folder

    image_path = tmp_path / "crop-then-hide-face.jpg"
    _write_image(image_path)
    item = _item("CROP_THEN_HIDE_FACE", image_path)

    first_pass = _record(
        item=item,
        has_person=True,
        face_count=1,
        face_visible=True,
        face_occluded=False,
        watermark_status="crop",
        crop_bounds={"x1": 0, "y1": 0, "x2": 64, "y2": 58},
    )
    second_pass = _record(
        item=item,
        has_person=True,
        face_count=1,
        face_visible=False,
        face_occluded=True,
        watermark_status="none",
        crop_bounds=None,
    )
    records = iter([first_pass, second_pass])

    crop_calls: list[str] = []
    trash_calls: list[str] = []

    class DummyEagleClient:
        def list_items(self, *, limit: int = 100, offset: int = 0, folder_id: str | None = None):
            return [item]

        def move_to_trash(self, *, ids: list[str]) -> None:
            trash_calls.extend(ids)

        def refresh_thumbnail(self, *, item_id: str) -> None:
            return None

    monkeypatch.setattr(
        "trackingface_vl.folder_cleanup.analyze_cleanup_item",
        lambda current_item, *, face_analyzer: next(records),
    )
    monkeypatch.setattr(
        "trackingface_vl.folder_cleanup.apply_crop_to_asset",
        lambda file_path, crop_bounds: crop_calls.append("CROP_THEN_HIDE_FACE"),
    )

    summary = cleanup_eagle_folder(
        eagle_client=DummyEagleClient(),
        root_folder_id="ROOT",
        output_root=tmp_path / "run",
        face_analyzer=object(),
        vlm_client=object(),
    )

    assert crop_calls == ["CROP_THEN_HIDE_FACE"]
    assert trash_calls == ["CROP_THEN_HIDE_FACE"]
    assert summary["cropped"] == 1
    assert summary["trashed_after_crop_recheck"] == 1
    assert summary["kept"] == 0
