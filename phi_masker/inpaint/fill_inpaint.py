"""
fill_inpaint.py

Simple, conservative masking strategy: fill masked pixels with the
local median intensity computed from a narrow border around each
connected masked region. This keeps the fill visually consistent
without applying complex inpainting.

This is intentionally conservative and safe for medical images.
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import Optional


def apply_fill(img: np.ndarray, mask: np.ndarray, border_width: int = 5) -> np.ndarray:
    """Fill masked pixels in `img` using local median from the border.

    Args:
        img: uint8 HxW or HxWx3 image
        mask: HxW binary mask (0/1 or 0/255). Areas with mask>0 will be filled.
        border_width: width in pixels of the border ring used to compute median value.

    Returns:
        filled image (same dtype and shape as input)
    """
    if img is None or mask is None:
        raise ValueError("img and mask required")

    # Normalize mask to 0/1 uint8
    m = mask.copy()
    if m.dtype != np.uint8:
        m = (m > 0).astype(np.uint8)
    else:
        m = (m > 0).astype(np.uint8)

    if m.sum() == 0:
        return img

    # Ensure 3-channel image for uniform handling
    gray_in = False
    if img.ndim == 2:
        img_color = np.stack([img, img, img], axis=-1)
        gray_in = True
    else:
        img_color = img.copy()

    H, W = m.shape

    # Label connected components in mask
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(m.astype('uint8'), connectivity=8)

    out = img_color.copy()

    for lbl in range(1, num_labels):
        comp_mask = (labels == lbl).astype('uint8')

        # create border ring by dilating comp_mask then subtracting eroded mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (border_width*2+1, border_width*2+1))
        dil = cv2.dilate(comp_mask, kernel, iterations=1)
        er = cv2.erode(comp_mask, kernel, iterations=1)
        ring = (dil - er).astype(bool)

        # if ring empty (very small region), expand with a small dilate
        if not ring.any():
            ring = cv2.dilate(comp_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)), iterations=1).astype(bool)
            ring = np.logical_and(ring, np.logical_not(comp_mask.astype(bool)))

        # sample pixels in the ring
        ring_idx = np.where(ring)
        if ring_idx[0].size == 0:
            # fallback: use global median excluding masked area
            sample = out[~m.astype(bool)]
            if sample.size == 0:
                fill_val = [0,0,0]
            else:
                fill_val = np.median(sample.reshape(-1,3), axis=0)
        else:
            sample = out[ring_idx]
            fill_val = np.median(sample.reshape(-1,3), axis=0)

        fill_val = np.clip(fill_val, 0, 255).astype(np.uint8)

        # apply fill to the component area
        comp_idx = np.where(comp_mask.astype(bool))
        out[comp_idx] = fill_val

    if gray_in:
        # convert back to grayscale by taking luminance approximation
        out_gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        return out_gray

    return out
