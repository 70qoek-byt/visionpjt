from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from vision_app.preprocessing import extract_features, mask_label


def jpeg_bytes(size: tuple[int, int] = (120, 300)) -> bytes:
    image = Image.new("RGB", size, (120, 140, 160))
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def test_features_have_fixed_finite_shape_across_input_sizes() -> None:
    small = extract_features(jpeg_bytes((120, 300)))
    large = extract_features(jpeg_bytes((500, 1263)))

    assert small.shape == large.shape
    assert np.isfinite(small).all()
    assert np.isfinite(large).all()


def test_invalid_image_is_reported() -> None:
    with pytest.raises(ValueError, match="이미지"):
        extract_features(b"not an image")


def test_mask_label_uses_any_nonzero_pixel(tmp_path) -> None:
    mask_path = tmp_path / "mask.bmp"
    mask = Image.new("L", (16, 16), 0)
    mask.save(mask_path)
    assert mask_label(mask_path) == 0

    mask.putpixel((8, 8), 1)
    mask.save(mask_path)
    assert mask_label(mask_path) == 1
