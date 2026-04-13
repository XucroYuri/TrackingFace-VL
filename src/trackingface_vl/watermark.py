from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import cv2
import numpy as np


@dataclass(slots=True)
class RoiSpec:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    threshold: int
    fallback: tuple[float, float, float, float]


PORTRAIT_SPECS = (
    RoiSpec("bottom_left", 0.00, 0.94, 0.70, 1.00, 24, (0.00, 0.952, 0.68, 1.00)),
    RoiSpec("bottom_right", 0.77, 0.90, 1.00, 1.00, 22, (0.77, 0.92, 1.00, 1.00)),
)

LANDSCAPE_SPECS = (
    RoiSpec("bottom_left", 0.00, 0.905, 0.58, 1.00, 24, (0.00, 0.915, 0.52, 1.00)),
    RoiSpec("bottom_right", 0.76, 0.88, 1.00, 1.00, 22, (0.76, 0.89, 1.00, 1.00)),
)


def classify_layout(image: np.ndarray) -> str:
    height, width = image.shape[:2]
    if width > height:
        return "landscape_regular"
    return "portrait_regular"


def detect_corner_watermarks(
    image: np.ndarray,
    *,
    use_fallback_boxes: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    boxes: list[dict[str, Any]] = []
    category = classify_layout(image)
    specs = PORTRAIT_SPECS if category == "portrait_regular" else LANDSCAPE_SPECS
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    for spec in specs:
        x1, y1, x2, y2 = _resolve_relative_box((spec.x1, spec.y1, spec.x2, spec.y2), width, height)
        roi_gray = gray[y1:y2, x1:x2]
        roi_bgr = image[y1:y2, x1:x2]
        local_mask = _detect_text_mask(roi_gray, roi_bgr, spec.threshold)
        roi_boxes = _mask_to_boxes(local_mask)
        if roi_boxes:
            for box in _merge_boxes(roi_boxes):
                expanded = _expand_box(
                    box,
                    roi_width=roi_gray.shape[1],
                    roi_height=roi_gray.shape[0],
                    margin_x=_margin_for_region(spec.name)[0],
                    margin_y=_margin_for_region(spec.name)[1],
                )
                ax1 = x1 + expanded[0]
                ay1 = y1 + expanded[1]
                ax2 = x1 + expanded[2]
                ay2 = y1 + expanded[3]
                mask[ay1:ay2, ax1:ax2] = 255
                boxes.append({"region": spec.name, "x1": ax1, "y1": ay1, "x2": ax2, "y2": ay2})
            continue

        if use_fallback_boxes:
            fx1, fy1, fx2, fy2 = _resolve_relative_box(spec.fallback, width, height)
            mask[fy1:fy2, fx1:fx2] = 255
            boxes.append({"region": spec.name, "x1": fx1, "y1": fy1, "x2": fx2, "y2": fy2})

    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    return mask, boxes


def classify_watermark_action(*, coverage_ratio: float, centered: bool, has_boxes: bool) -> str:
    if not has_boxes:
        return "none"
    if centered or coverage_ratio > 0.5:
        return "archive"
    return "crop"


def crop_image_to_remove_corner_watermark(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    boxes: list[dict[str, Any]] | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if mask is None or not np.any(mask):
        return _build_no_crop_result(image)

    resolved_options = dict(options or {})
    height, width = image.shape[:2]
    source_box, source_regions = _resolve_crop_source_box(
        mask=mask,
        boxes=boxes or [],
        width=width,
        height=height,
        padding=max(0, int(resolved_options.get("crop_padding", 0))),
    )
    crop_bounds, crop_edge = _choose_crop_bounds(
        width=width,
        height=height,
        source_box=source_box,
        boxes=boxes or [],
        options=resolved_options,
    )
    if not crop_bounds_are_safe(width=width, height=height, crop_bounds=crop_bounds, options=resolved_options):
        return _build_no_crop_result(image, source_regions=source_regions)
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_bounds
    cropped = image[crop_y1:crop_y2, crop_x1:crop_x2].copy()

    return {
        "restored": cropped,
        "meta": {
            "crop_applied": True,
            "crop_edge": crop_edge,
            "crop_bounds": {
                "x1": int(crop_x1),
                "y1": int(crop_y1),
                "x2": int(crop_x2),
                "y2": int(crop_y2),
            },
            "source_regions": source_regions,
        },
    }


def crop_bounds_are_safe(
    *,
    width: int,
    height: int,
    crop_bounds: tuple[int, int, int, int] | dict[str, Any],
    options: dict[str, Any] | None = None,
) -> bool:
    resolved_options = dict(options or {})
    if isinstance(crop_bounds, dict):
        try:
            x1 = int(crop_bounds["x1"])
            y1 = int(crop_bounds["y1"])
            x2 = int(crop_bounds["x2"])
            y2 = int(crop_bounds["y2"])
        except (KeyError, TypeError, ValueError):
            return False
    else:
        x1, y1, x2, y2 = crop_bounds

    if width <= 0 or height <= 0:
        return False
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
        return False

    left_ratio = x1 / float(width)
    top_ratio = y1 / float(height)
    right_ratio = max(0, width - x2) / float(width)
    bottom_ratio = max(0, height - y2) / float(height)

    max_top_crop_ratio = float(resolved_options.get("max_top_crop_ratio", 0.0))
    max_side_crop_ratio = float(resolved_options.get("max_side_crop_ratio", 0.12))
    max_bottom_crop_ratio = float(resolved_options.get("max_bottom_crop_ratio", 0.12))

    if top_ratio > max_top_crop_ratio:
        return False
    if left_ratio > max_side_crop_ratio or right_ratio > max_side_crop_ratio:
        return False
    if bottom_ratio > max_bottom_crop_ratio:
        return False
    return True


def _resolve_relative_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    return (
        int(width * box[0]),
        int(height * box[1]),
        int(width * box[2]),
        int(height * box[3]),
    )


def _detect_text_mask(gray_roi: np.ndarray, bgr_roi: np.ndarray, threshold_value: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    top_hat = cv2.morphologyEx(gray_roi, cv2.MORPH_TOPHAT, kernel)
    _, bright_small = cv2.threshold(top_hat, threshold_value, 255, cv2.THRESH_BINARY)

    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    white_pixels = (((hsv[..., 1] < 70) & (hsv[..., 2] > 150)).astype(np.uint8) * 255)
    candidate = cv2.bitwise_and(bright_small, white_pixels)
    return cv2.morphologyEx(
        candidate,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )


def _mask_to_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes: list[tuple[int, int, int, int]] = []
    pixel_budget = mask.shape[0] * mask.shape[1]

    for index in range(1, component_count):
        x, y, width, height, area = stats[index]
        if area < 8 or area > pixel_budget * 0.25:
            continue
        if width < 2 or height < 2:
            continue
        boxes.append((x, y, x + width, y + height))
    return boxes


def _merge_boxes(boxes: Iterable[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    boxes = list(boxes)
    if not boxes:
        return []
    return [(
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )]


def _expand_box(
    box: tuple[int, int, int, int],
    *,
    roi_width: int,
    roi_height: int,
    margin_x: int,
    margin_y: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        max(0, x1 - margin_x),
        max(0, y1 - margin_y),
        min(roi_width, x2 + margin_x),
        min(roi_height, y2 + margin_y),
    )


def _margin_for_region(region_name: str) -> tuple[int, int]:
    if region_name == "top_band":
        return (8, 10)
    if region_name == "bottom_left":
        return (12, 6)
    return (8, 6)


def _resolve_crop_source_box(
    *,
    mask: np.ndarray,
    boxes: list[dict[str, Any]],
    width: int,
    height: int,
    padding: int,
) -> tuple[tuple[int, int, int, int], list[str]]:
    valid_boxes: list[tuple[int, int, int, int]] = []
    regions: list[str] = []
    for box in boxes:
        try:
            x1 = int(box["x1"])
            y1 = int(box["y1"])
            x2 = int(box["x2"])
            y2 = int(box["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        valid_boxes.append((x1, y1, x2, y2))
        region = str(box.get("region") or "").strip()
        if region and region not in regions:
            regions.append(region)

    if valid_boxes:
        return (
            max(0, min(box[0] for box in valid_boxes) - padding),
            max(0, min(box[1] for box in valid_boxes) - padding),
            min(width, max(box[2] for box in valid_boxes) + padding),
            min(height, max(box[3] for box in valid_boxes) + padding),
        ), regions

    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("corner crop requires a non-empty mask or detection boxes")
    return (
        max(0, int(xs.min()) - padding),
        max(0, int(ys.min()) - padding),
        min(width, int(xs.max()) + 1 + padding),
        min(height, int(ys.max()) + 1 + padding),
    ), regions


def _choose_crop_bounds(
    *,
    width: int,
    height: int,
    source_box: tuple[int, int, int, int],
    boxes: list[dict[str, Any]],
    options: dict[str, Any],
) -> tuple[tuple[int, int, int, int], str]:
    edge_bounds, edge_label = _choose_multi_edge_crop_bounds(
        width=width,
        height=height,
        boxes=boxes,
        options=options,
    )
    if edge_bounds is not None and edge_label is not None:
        return edge_bounds, edge_label

    x1, y1, x2, y2 = source_box
    edge_tolerance = int(options.get("edge_tolerance", max(8, round(min(width, height) * 0.08))))
    minimum_output_width = max(1, int(options.get("min_output_width", 1)))
    minimum_output_height = max(1, int(options.get("min_output_height", 1)))
    distances = {
        "left": x1,
        "right": max(0, width - x2),
        "top": y1,
        "bottom": max(0, height - y2),
    }

    candidate_edges: list[str] = []
    for edge, distance in distances.items():
        if distance <= edge_tolerance:
            candidate_edges.append(edge)
    if not candidate_edges:
        candidate_edges.append(min(distances.items(), key=lambda item: item[1])[0])

    candidates: list[tuple[int, str, tuple[int, int, int, int]]] = []
    for edge in candidate_edges:
        if edge == "left":
            bounds = (x2, 0, width, height)
        elif edge == "right":
            bounds = (0, 0, x1, height)
        elif edge == "top":
            bounds = (0, y2, width, height)
        else:
            bounds = (0, 0, width, y1)

        crop_x1, crop_y1, crop_x2, crop_y2 = bounds
        kept_width = crop_x2 - crop_x1
        kept_height = crop_y2 - crop_y1
        if kept_width < minimum_output_width or kept_height < minimum_output_height:
            continue
        removed_area = (width * height) - (kept_width * kept_height)
        candidates.append((removed_area, edge, bounds))

    if not candidates:
        raise ValueError("corner crop could not produce a non-empty output")
    _, edge, bounds = min(candidates, key=lambda item: item[0])
    return bounds, edge


def _choose_multi_edge_crop_bounds(
    *,
    width: int,
    height: int,
    boxes: list[dict[str, Any]],
    options: dict[str, Any],
) -> tuple[tuple[int, int, int, int] | None, str | None]:
    if not boxes:
        return None, None

    crop_left = 0
    crop_top = 0
    crop_right = width
    crop_bottom = height
    active_edges: list[str] = []
    edge_tolerance = int(options.get("edge_tolerance", max(8, round(min(width, height) * 0.08))))

    for box in boxes:
        try:
            x1 = int(box["x1"])
            y1 = int(box["y1"])
            x2 = int(box["x2"])
            y2 = int(box["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue

        edges = _infer_crop_edges(box, width=width, height=height, edge_tolerance=edge_tolerance)
        for edge in edges:
            if edge == "left":
                crop_left = max(crop_left, x2)
            elif edge == "right":
                crop_right = min(crop_right, x1)
            elif edge == "top":
                crop_top = max(crop_top, y2)
            elif edge == "bottom":
                crop_bottom = min(crop_bottom, y1)
            if edge not in active_edges:
                active_edges.append(edge)

    minimum_output_width = max(1, int(options.get("min_output_width", 1)))
    minimum_output_height = max(1, int(options.get("min_output_height", 1)))
    if crop_right - crop_left < minimum_output_width or crop_bottom - crop_top < minimum_output_height:
        return None, None
    if (crop_left, crop_top, crop_right, crop_bottom) == (0, 0, width, height):
        return None, None

    active_edges.sort(key=("left", "top", "right", "bottom").index)
    return (crop_left, crop_top, crop_right, crop_bottom), "+".join(active_edges)


def _infer_crop_edges(
    box: dict[str, Any],
    *,
    width: int,
    height: int,
    edge_tolerance: int,
) -> list[str]:
    region = str(box.get("region") or "").strip().lower()
    if region.startswith("top"):
        return ["top"]
    if region.startswith("bottom"):
        return ["bottom"]
    if region.startswith("left"):
        return ["left"]
    if region.startswith("right"):
        return ["right"]

    inferred: list[str] = []
    try:
        x1 = int(box["x1"])
        y1 = int(box["y1"])
        x2 = int(box["x2"])
        y2 = int(box["y2"])
    except (KeyError, TypeError, ValueError):
        return inferred

    if x1 <= edge_tolerance:
        inferred.append("left")
    if width - x2 <= edge_tolerance:
        inferred.append("right")
    if y1 <= edge_tolerance:
        inferred.append("top")
    if height - y2 <= edge_tolerance:
        inferred.append("bottom")
    return inferred


def _build_no_crop_result(image: np.ndarray, *, source_regions: list[str] | None = None) -> dict[str, Any]:
    return {
        "restored": image.copy(),
        "meta": {
            "crop_applied": False,
            "crop_edge": None,
            "crop_bounds": None,
            "source_regions": list(source_regions or []),
        },
    }
