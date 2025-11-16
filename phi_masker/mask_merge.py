# combine stroke masks + bounding logic
"""
mask_merge.py

Combines all PHI region masks returned by matcher into a single binary
mask aligned with the working uint8 image.

Also applies light morphological smoothing to ensure clean inpainting
boundaries.
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import List, Dict, Any


# ------------------------------------------------------------
# Merge all PHI region masks
# ------------------------------------------------------------
def merge_regions(img: np.ndarray, phi_regions: List[Dict[str, Any]]) -> np.ndarray:
    """
    Returns final mask (uint8, 0 or 1) same shape as img.
    """
    H, W = img.shape[:2]
    final = np.zeros((H, W), dtype=np.uint8)

    for region in phi_regions:
        m = region.get("merged_mask")
        if m is None:
            continue
        # OR merge
        final = np.logical_or(final, m).astype(np.uint8)

    # Smooth boundaries slightly for inpainting
    kernel = np.ones((3, 3), np.uint8)
    final = cv2.dilate(final, kernel, iterations=1)
    final = cv2.erode(final, kernel, iterations=1)

    return final
