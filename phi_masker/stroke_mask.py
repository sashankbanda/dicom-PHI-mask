# pixel-accurate mask extraction
"""
stroke_mask.py

Given a bounding box and the working image, extract a tight pixel-level
mask around actual text strokes. This avoids removing diagnostic content.

The mask is built using local filtering, gradients, thresholding, and
morphology. If stroke extraction fails, returns a minimal rectangular mask.
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import Dict, Any, Optional


# ------------------------------------------------------------
# Build pixel-accurate stroke mask
# ------------------------------------------------------------
def build_mask(img: np.ndarray, det: Dict[str, Any], pad: int = 8) -> Optional[np.ndarray]:
    """
    Returns a binary mask the same size as `img`.
    Mask contains 1s where the text strokes are.
    """
    try:
        box = det.get("box")
        if box is None:
            return None

        # Convert quad box to axis-aligned crop
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x1, x2 = max(0, min(xs) - pad), min(img.shape[1], max(xs) + pad)
        y1, y2 = max(0, min(ys) - pad), min(img.shape[0], max(ys) + pad)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        # Step 1: denoise lightly
        blur = cv2.bilateralFilter(crop, 7, 75, 75)

        # Step 2: gradient magnitude
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)

        # Step 3: normalize gradient and threshold
        if mag.max() > 0:
            mag_norm = (mag / mag.max() * 255).astype(np.uint8)
        else:
            mag_norm = np.zeros_like(mag, dtype=np.uint8)

        # adaptive threshold
        thr = cv2.adaptiveThreshold(
            mag_norm,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            15,
            -10,
        )

        # Step 4: thin + clean using morphology
        # Remove isolated noise
        kernel = np.ones((2, 2), np.uint8)
        clean = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)

        # Step 5: connected components filter
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        h, w = clean.shape
        min_area = max(8, int(0.0003 * (h * w)))

        mask_local = np.zeros_like(clean)
        for i in range(1, num_labels):  # skip background
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                x, y, bw, bh, _ = stats[i]
                mask_local[labels == i] = 255

        # Fallback if stroke mask is empty
        if mask_local.sum() < 10:
            fallback = np.zeros_like(img)
            fallback[y1:y2, x1:x2] = 255
            return fallback

        # Expand slight padding inside crop
        mask_local = cv2.dilate(mask_local, kernel, iterations=1)

        # Place mask into full-size canvas
        mask = np.zeros_like(img)
        mask[y1:y2, x1:x2] = mask_local
        mask = (mask > 0).astype(np.uint8)

        return mask

    except Exception:
        return None
