"""
open_cv_inpaint.py

Simple OpenCV-based inpainting helper used as a fallback or for fast
local testing. Exposes `apply_inpaint(image_uint8, mask_uint8)` which
returns an inpainted uint8 image.
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import Optional


def apply_inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Inpaint img (uint8) using OpenCV Telea.

    img: HxW or HxWx3 uint8
    mask: HxW binary (0/1) or 0/255

    Returns inpainted image same shape as img.
    """
    if img is None or mask is None:
        raise ValueError("img and mask required")

    if img.ndim == 2:
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img_color = img

    m = mask.copy()
    if m.dtype != np.uint8:
        m = (m > 0).astype(np.uint8) * 255
    elif m.max() == 1:
        m = m * 255

    res = cv2.inpaint(img_color, m, 3, cv2.INPAINT_TELEA)

    # if original was grayscale, convert back
    if img.ndim == 2:
        res_gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
        return res_gray
    return res
