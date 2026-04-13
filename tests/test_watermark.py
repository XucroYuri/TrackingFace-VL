import cv2
import numpy as np

from trackingface_vl.watermark import classify_watermark_action, crop_image_to_remove_corner_watermark, detect_corner_watermarks


def test_corner_watermark_maps_to_crop() -> None:
    action = classify_watermark_action(coverage_ratio=0.08, centered=False, has_boxes=True)
    assert action == "crop"


def test_heavy_watermark_maps_to_archive() -> None:
    action = classify_watermark_action(coverage_ratio=0.65, centered=False, has_boxes=True)
    assert action == "archive"


def test_left_edge_crop_removes_marked_corner() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[:, :12] = 255

    result = crop_image_to_remove_corner_watermark(image, mask)

    assert result["meta"]["crop_edge"] == "left"
    assert result["restored"].shape[1] == 88


def test_blank_image_does_not_generate_fallback_watermark_boxes() -> None:
    image = np.zeros((120, 120, 3), dtype=np.uint8)

    mask, boxes = detect_corner_watermarks(image)

    assert int(mask.sum()) == 0
    assert boxes == []


def test_crop_skips_top_only_detection_boxes() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    boxes = [{"region": "top_band", "x1": 0, "y1": 0, "x2": 100, "y2": 10}]
    mask[0:10, :] = 255

    result = crop_image_to_remove_corner_watermark(image, mask, boxes=boxes)

    assert result["meta"]["crop_applied"] is False
    assert result["meta"]["crop_edge"] is None
    assert result["meta"]["crop_bounds"] is None
    assert result["restored"].shape[:2] == (100, 100)


def test_detect_corner_watermarks_ignores_top_band_text() -> None:
    image = np.full((180, 240, 3), 40, dtype=np.uint8)
    cv2.putText(image, "XINGYAN", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    mask, boxes = detect_corner_watermarks(image)

    assert int(mask.sum()) == 0
    assert boxes == []


def test_crop_can_remove_bottom_edge_boxes_together() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    boxes = [
        {"region": "bottom_left", "x1": 0, "y1": 90, "x2": 60, "y2": 100},
        {"region": "bottom_right", "x1": 70, "y1": 90, "x2": 100, "y2": 100},
    ]
    mask[90:100, 0:60] = 255
    mask[90:100, 70:100] = 255

    result = crop_image_to_remove_corner_watermark(image, mask, boxes=boxes)

    assert result["meta"]["crop_edge"] == "bottom"
    assert result["meta"]["crop_bounds"] == {"x1": 0, "y1": 0, "x2": 100, "y2": 90}
    assert result["restored"].shape[:2] == (90, 100)


def test_detect_corner_watermarks_finds_bottom_corner_text() -> None:
    image = np.full((180, 240, 3), 40, dtype=np.uint8)
    cv2.putText(image, "XINGYAN", (4, 174), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    mask, boxes = detect_corner_watermarks(image)

    assert int(mask.sum()) > 0
    assert any(box["region"] == "bottom_left" for box in boxes)
