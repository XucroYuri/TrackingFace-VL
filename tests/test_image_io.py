from pathlib import Path

import numpy as np

from trackingface_vl.image_io import read_image, write_image


def test_read_and_write_image_supports_unicode_paths(tmp_path: Path) -> None:
    image = np.full((32, 24, 3), 127, dtype=np.uint8)
    image_path = tmp_path / "中文路径.jpg"

    write_image(image_path, image)
    loaded = read_image(image_path)

    assert loaded.shape == image.shape
