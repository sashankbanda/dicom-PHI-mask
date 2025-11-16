# VOI LUT, windowing, clahe, inversion
"""
preprocess.py

Takes the float32 DICOM pixel array produced by dicom_io.extract_pixels
and converts it into a clean uint8 working image for OCR + detectors.

Also includes helper transforms like CLAHE and inversion.
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import Dict, Tuple


# ----------------------------------------------------------
# Prepare working uint8 image
# ----------------------------------------------------------
def prepare_working_image(arr: np.ndarray) -> np.ndarray:
    """
    Convert float32 VOI-LUT-applied image to uint8.
    Uses percentile-based normalization to avoid being skewed by
    small bright pixels.
    """
    img = arr.copy().astype(np.float32)

    # percentile clipping to stabilize contrast
    p_low = np.percentile(img, 1)
    p_high = np.percentile(img, 99)
    if p_high <= p_low:
        p_low, p_high = img.min(), img.max()

    img = np.clip((img - p_low) / (p_high - p_low + 1e-5), 0, 1)
    img = (img * 255).astype(np.uint8)

    return img


# ----------------------------------------------------------
# Optional transforms (not yet used in pipeline, but ready)
# ----------------------------------------------------------
def apply_clahe(img: np.ndarray, clip_limit=2.0, tile_size=(8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    return clahe.apply(img)


def invert(img: np.ndarray) -> np.ndarray:
    return 255 - img


def scale_image(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    nh, nw = int(h * scale), int(w * scale)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
