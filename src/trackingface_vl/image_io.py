from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode image at {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    suffix = path.suffix.lower() or ".jpg"
    extension = suffix if suffix.startswith(".") else f".{suffix}"
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise ValueError(f"Unable to encode image for {path}")
    encoded.tofile(path)
