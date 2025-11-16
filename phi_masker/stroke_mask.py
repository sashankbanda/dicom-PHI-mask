# phi_masker/stroke_mask.py
"""
Robust pixel-level stroke mask extraction.

Design:
- Works on the uint8 working image.
- Extracts a tight binary mask (0/1) for actual text strokes.
- Uses multiple signals:
    1. Gradient magnitude (Sobel)
    2. MSER (good for faint or low-contrast text)
    3. Local adaptive threshold
- Combines these to form a reliable mask inside the detection box.
- If everything fails, uses a very small fallback rectangle
  (not the entire detection box).
- Always returns a full-image binary mask (H x W), values {0,1}.

This module avoids aggressive padding and tries hard not to erase clinical content.
"""

from __future__ import annotations
from typing import Dict, Any, Optional, List
import numpy as np
import cv2


def _crop(img: np.ndarray, box: List, pad: int = 4):
    """Crop a padded rectangle from the quad-box detection."""
    xs = [int(round(p[0])) for p in box]
    ys = [int(round(p[1])) for p in box]
    H, W = img.shape[:2]

    x1 = max(0, min(xs) - pad)
    x2 = min(W, max(xs) + pad)
    y1 = max(0, min(ys) - pad)
    y2 = min(H, max(ys) + pad)
    if x2 <= x1 or y2 <= y1:
        return None, (0,0,0,0)
    return img[y1:y2, x1:x2], (x1, y1, x2, y2)


def _small_fallback_mask(full_shape, crop_box, thickness=2):
    """Very small rectangle fallback mask, avoiding wiping large areas."""
    H, W = full_shape
    x1, y1, x2, y2 = crop_box
    cw = x2 - x1
    ch = y2 - y1
    if cw <= 0 or ch <= 0:
        return np.zeros((H,W), dtype=np.uint8)

    # shrink fallback region
    px = max(1, int(cw * 0.15))
    py = max(1, int(ch * 0.15))
    fx1 = x1 + px
    fy1 = y1 + py
    fx2 = x2 - px
    fy2 = y2 - py
    if fx2 <= fx1 or fy2 <= fy1:
        fx1, fy1 = x1, y1
        fx2, fy2 = x2, y2

    mask = np.zeros((H,W), dtype=np.uint8)
    mask[fy1:fy2, fx1:fx2] = 1
    return mask


def build_mask(img: np.ndarray, det: Dict[str, Any], pad: int = 4) -> Optional[np.ndarray]:
    """
    Build a pixel-accurate stroke mask for the detected region.

    Args:
        img: uint8 grayscale working image (H x W)
        det: detection dict {"box": [...], "text": str, ...}
        pad: small padding in pixels for local crop.

    Returns:
        mask: full-size (H x W) binary mask (0/1)
    """

    if img is None or det is None:
        return None

    box = det.get("box")
    if box is None:
        return None

    # 1) Crop region
    crop, (x1, y1, x2, y2) = _crop(img, box, pad=pad)
    if crop is None or crop.size == 0:
        return None

    # Defensive: if detection is extremely large, skip stroke mask
    ch, cw = crop.shape
    if ch * cw > img.size * 0.20:  # >20% of image = probably false positive box
        return _small_fallback_mask(img.shape, (x1, y1, x2, y2))

    # Working area
    roi = crop.astype(np.uint8)

    # 2) Gradient-based detection
    try:
        gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        if mag.max() > 0:
            mag_norm = (mag / mag.max() * 255).astype(np.uint8)
        else:
            mag_norm = np.zeros_like(roi)
        thr_grad = cv2.adaptiveThreshold(
            mag_norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 15, -5
        )
    except Exception:
        thr_grad = np.zeros_like(roi)

    # 3) MSER detection (good for faint / burned-in overlays)
    mser_mask = np.zeros_like(roi)
    try:
        mser = cv2.MSER_create(_min_area=15, _max_area=int(0.1 * roi.size))
        regions, _ = mser.detectRegions(roi)
        for pts in regions:
            pts = np.array(pts, dtype=np.int32)
            cv2.fillPoly(mser_mask, [pts], 255)
    except Exception:
        pass

    # 4) Adaptive threshold (light)
    try:
        thr_local = cv2.adaptiveThreshold(
            roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV, 21, 7
        )
    except Exception:
        thr_local = np.zeros_like(roi)

    # Combine all signals
    combo = (
        (thr_grad > 0).astype(np.uint8) |
        (mser_mask > 0).astype(np.uint8) |
        (thr_local > 0).astype(np.uint8)
    )

    # 5) Clean up small noise
    try:
        kernel = np.ones((2,2), np.uint8)
        combo = cv2.morphologyEx(combo, cv2.MORPH_OPEN, kernel, iterations=1)
    except Exception:
        pass

    # 6) Connected components filter SMALL areas
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combo, connectivity=8)
    mask_local = np.zeros_like(combo, dtype=np.uint8)

    # Minimum area threshold (small but avoids pure noise)
    min_area = max(6, int(0.0002 * (ch * cw)))

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            mask_local[labels == i] = 1

    # If nothing survived → use tiny fallback
    if mask_local.sum() <= 6:
        return _small_fallback_mask(img.shape, (x1, y1, x2, y2))

    # 7) Slight dilation to include full text strokes
    try:
        kernel = np.ones((2,2), np.uint8)
        mask_local = cv2.dilate(mask_local, kernel, iterations=1)
    except Exception:
        pass

    # 8) Paste back into full-size mask
    mask_full = np.zeros(img.shape, dtype=np.uint8)
    mask_full[y1:y2, x1:x2] = mask_local

    return mask_full
