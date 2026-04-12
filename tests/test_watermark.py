import numpy as np

from trackingface_vl.watermark import classify_watermark_action, crop_image_to_remove_corner_watermark


def test_corner_watermark_maps_to_crop() -> None:
    action = classify_watermark_action(coverage_ratio=0.08, centered=False, has_boxes=True)
    assert action == "crop"


def test_left_edge_crop_removes_marked_corner() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[:, :12] = 255

    result = crop_image_to_remove_corner_watermark(image, mask)

    assert result["meta"]["crop_edge"] == "left"
    assert result["restored"].shape[1] == 88


def test_blank_image_does_not_generate_fallback_watermark_boxes() -> None:
    from trackingface_vl.watermark import detect_corner_watermarks

    image = np.zeros((120, 120, 3), dtype=np.uint8)

    mask, boxes = detect_corner_watermarks(image)

    assert int(mask.sum()) == 0
    assert boxes == []
