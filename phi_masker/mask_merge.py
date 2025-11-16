# phi_masker/mask_merge.py
"""
Merge PHI region masks into a final binary mask.

Goals:
- Combine stroke masks from the matcher into one clean HxW binary mask.
- Avoid large dilation/erosion that wipes out nearby anatomy.
- Apply small feathering (1px) so inpaint edges look natural.
- Ensure the final mask contains only values {0,1}.
"""

from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
import cv2


def merge_regions(img: np.ndarray, phi_regions: List[Dict[str, Any]]) -> np.ndarray:
    """
    Args:
        img: uint8 working image (H x W)
        phi_regions: output from matcher, each containing "merged_mask"

    Returns:
        final_mask: H x W binary mask (0/1)
    """

    if img is None or not phi_regions:
        return np.zeros(img.shape[:2], dtype=np.uint8)

    H, W = img.shape[:2]
    final = np.zeros((H, W), dtype=np.uint8)

    # 1) OR all masks into final
    for r in phi_regions:
        m = r.get("merged_mask")
        if m is not None:
            final |= (m > 0).astype(np.uint8)

    if final.sum() == 0:
        return final

    # 2) Remove noise: small openings (very conservative)
    try:
        small_kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(final, cv2.MORPH_OPEN, small_kernel, iterations=1)
    except Exception:
        cleaned = final.copy()

    # 3) Feather edges slightly for inpainting
    #    This avoids sharp edges in the filled area.
    try:
        feather_kernel = np.ones((3, 3), np.uint8)
        dil = cv2.dilate(cleaned, feather_kernel, iterations=1)
        final_mask = np.logical_or(cleaned, dil).astype(np.uint8)
    except Exception:
        final_mask = cleaned.astype(np.uint8)

    return final_mask
