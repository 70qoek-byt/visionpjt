from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import PIL
import scipy
import sklearn
import skimage
from PIL import Image, UnidentifiedImageError
from skimage.feature import hog

IMAGE_SIZE = (512, 1280)
HOG_CONFIG = {
    "orientations": 9,
    "pixels_per_cell": (32, 32),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}
BRIGHTNESS_GRID = (8, 8)
FEATURE_CONFIG = {
    "image_size_width_height": list(IMAGE_SIZE),
    "input_color": "grayscale",
    "pixel_range": [0.0, 1.0],
    "resize": "Pillow bilinear",
    "hog": {
        "orientations": HOG_CONFIG["orientations"],
        "pixels_per_cell": list(HOG_CONFIG["pixels_per_cell"]),
        "cells_per_block": list(HOG_CONFIG["cells_per_block"]),
        "block_norm": HOG_CONFIG["block_norm"],
    },
    "brightness": {
        "features": ["mean", "standard_deviation", "p10", "p90"],
        "grid": list(BRIGHTNESS_GRID),
        "grid_feature": "mean_intensity_per_cell",
    },
    "feature_scaling": "StandardScaler fitted on training features only",
}
RUNTIME_VERSIONS = {
    "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    "numpy": np.__version__,
    "pillow": PIL.__version__,
    "scipy": scipy.__version__,
    "scikit_image": skimage.__version__,
    "scikit_learn": sklearn.__version__,
    "joblib": joblib.__version__,
}


def decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("이미지 파일이 비어 있습니다.")
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.width > 10_000 or source.height > 10_000 or source.width * source.height > 40_000_000:
                raise ValueError("이미지 해상도가 허용 범위를 초과합니다.")
            grayscale = source.convert("L")
            resized = grayscale.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
            return np.asarray(resized, dtype=np.float32) / 255.0
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("지원하지 않거나 손상된 이미지입니다.") from exc


def extract_features_from_gray(gray: np.ndarray) -> np.ndarray:
    if gray.shape != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
        raise ValueError(f"전처리된 이미지 크기가 올바르지 않습니다: {gray.shape}")
    if not np.isfinite(gray).all():
        raise ValueError("이미지에 유효하지 않은 픽셀 값이 있습니다.")

    hog_features = hog(
        gray,
        orientations=HOG_CONFIG["orientations"],
        pixels_per_cell=HOG_CONFIG["pixels_per_cell"],
        cells_per_block=HOG_CONFIG["cells_per_block"],
        block_norm=HOG_CONFIG["block_norm"],
        feature_vector=True,
    )
    height, width = gray.shape
    grid_y, grid_x = BRIGHTNESS_GRID
    cells = gray.reshape(grid_y, height // grid_y, grid_x, width // grid_x)
    grid_means = cells.mean(axis=(1, 3)).ravel()
    brightness_features = np.concatenate(
        (
            np.asarray(
                [
                    gray.mean(),
                    gray.std(),
                    np.quantile(gray, 0.1),
                    np.quantile(gray, 0.9),
                ],
                dtype=np.float32,
            ),
            grid_means.astype(np.float32),
        )
    )
    return np.concatenate((hog_features.astype(np.float32), brightness_features))


def extract_features(image_bytes: bytes) -> np.ndarray:
    return extract_features_from_gray(decode_image(image_bytes))


def extract_features_from_path(image_path: Path) -> np.ndarray:
    return extract_features(image_path.read_bytes())


def mask_label(mask_path: Path) -> int:
    try:
        with Image.open(mask_path) as mask:
            mask.load()
            return int(np.any(np.asarray(mask) > 0))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"마스크를 디코딩할 수 없습니다: {mask_path}") from exc
