# phi_masker/inpaint/fill_inpaint.py
"""
Local-median inpainting (safe mode).

Design:
- No deep models.
- No Telea/NSS smoothing that creates dark haloes.
- Purely local statistics: for each connected mask region, fill with the
  median of a tight border ring.
- Clean and stable for radiology images.
- Handles grayscale or BGR images.

Returns a uint8 image same shape as the input.
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import cv2


def apply_fill(img: np.ndarray, mask: np.ndarray, border: int = 4) -> np.ndarray:
    """
    Fill masked pixels in `img` using local median of the neighborhood.

    Args:
        img: uint8 image (H x W or H x W x 3)
        mask: binary mask H x W (0/1 or 0/255)
        border: pixels around each component to sample from

    Returns:
        filled (same type/shape as img)
    """
    if img is None or mask is None:
        raise ValueError("img and mask required")

    # Normalize mask to 0/1
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return img

    # Work in color form internally
    gray_input = False
    if img.ndim == 2:
        gray_input = True
        base = np.stack([img, img, img], axis=-1)
    else:
        base = img.copy()

    H, W = m.shape
    out = base.copy()

    # Connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)

    for lbl in range(1, num_labels):
        comp = (labels == lbl).astype(np.uint8)

        # dilate + erode to form border ring
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (border*2+1, border*2+1))

        try:
            dil = cv2.dilate(comp, k, iterations=1)
            er = cv2.erode(comp, k, iterations=1)
        except Exception:
            # fallback small kernel
            k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
            dil = cv2.dilate(comp, k2, iterations=1)
            er = cv2.erode(comp, k2, iterations=1)

        ring = np.logical_and(dil.astype(bool), np.logical_not(er.astype(bool)))

        ring_idx = np.where(ring)
        if ring_idx[0].size == 0:
            # global fallback: median from all non-masked pixels
            safe_pixels = base[(m == 0)]
            if safe_pixels.size == 0:
                fill_val = np.array([0,0,0], dtype=np.uint8)
            else:
                fill_val = np.median(safe_pixels.reshape(-1,3), axis=0).astype(np.uint8)
        else:
            samples = base[ring_idx]
            fill_val = np.median(samples.reshape(-1,3), axis=0).astype(np.uint8)

        # Apply fill
        comp_idx = np.where(comp)
        out[comp_idx] = fill_val

    # Convert back to grayscale if needed
    if gray_input:
        out_gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        return out_gray

    return out
