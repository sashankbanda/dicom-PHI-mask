"""
mask_merge.py

Combine per-region PHI masks into a single clean binary mask suitable
for conservative fill or inpainting. This module is defensive:

- unions masks from matcher regions,
- removes tiny islands,
- applies a small morphological smoothing (dilate -> erode),
- enforces a maximum-mask-area fraction (safety guard),
- optionally returns a debug overlay image.

Public API:
    merge_regions(img, phi_regions, *, pad=3, min_area_px=20,
                  dilate_iter=1, erode_iter=1, max_mask_fraction=0.2,
                  return_debug=False)

Returns:
    (mask: np.ndarray (HxW uint8 binary 0/1), debug_overlay or None)

    -------------------------------------------
    Quick notes & usage

Default settings are conservative: min_area_px=20 and max_mask_fraction=0.2.

Adjust min_area_px down if your text masks are very small; raise if you get noisy fragments.

Lower max_mask_fraction if you want stricter safety.

dilate_iter helps join disconnected stroke masks (useful when text is faint and segmented).

return_debug=True helps during development to visualize whether masks cover correct areas.
"""
from __future__ import annotations

import numpy as np
import cv2
import logging
from typing import List, Dict, Any, Tuple, Optional

_logger = logging.getLogger("mask_merge")


def _to_binary(mask: np.ndarray) -> Optional[np.ndarray]:
    """Normalize mask to boolean/0-1 uint8 array. Returns None if input invalid."""
    if mask is None:
        return None
    try:
        m = np.asarray(mask)
    except Exception:
        return None

    if m.dtype != np.uint8:
        m = (m > 0).astype(np.uint8)
    else:
        # if 0/255 -> convert to 0/1
        if m.max() > 1:
            m = (m > 0).astype(np.uint8)
    return m


def _remove_small_components(bin_mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """Remove connected components smaller than min_area_px."""
    if bin_mask is None:
        return bin_mask
    if bin_mask.sum() == 0:
        return bin_mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bin_mask.astype(np.uint8), connectivity=8
    )
    out = np.zeros_like(bin_mask, dtype=np.uint8)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_area_px:
            out[labels == lbl] = 1
    return out


def _enforce_max_fraction(bin_mask: np.ndarray, max_fraction: float) -> np.ndarray:
    """If mask exceeds max_fraction of image, reduce by keeping largest components."""
    H, W = bin_mask.shape[:2]
    total_px = int(H * W)
    mask_px = int(bin_mask.sum())
    if total_px == 0:
        return bin_mask
    if (mask_px / total_px) <= max_fraction:
        return bin_mask

    # need to downsample: sort components by area and keep largest until under threshold
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bin_mask.astype(np.uint8), connectivity=8
    )
    comps = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        comps.append((lbl, area))
    comps.sort(key=lambda x: x[1], reverse=True)

    out = np.zeros_like(bin_mask, dtype=np.uint8)
    kept_px = 0
    kept = 0
    for lbl, area in comps:
        if (kept_px + area) / total_px <= max_fraction:
            out[labels == lbl] = 1
            kept_px += area
            kept += 1
        else:
            # skip components that would exceed the cap
            continue

    _logger.warning(
        "mask_merge: final mask exceeded max_fraction; reduced components from %d to %d, kept pixels %d/%d",
        len(comps), kept, kept_px, total_px,
    )
    return out


def merge_regions(
    img: np.ndarray,
    phi_regions: List[Dict[str, Any]],
    *,
    pad: int = 3,
    min_area_px: int = 20,
    dilate_iter: int = 1,
    erode_iter: int = 1,
    max_mask_fraction: float = 0.20,
    return_debug: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Merge all PHI region masks into a final binary mask (0/1 uint8).

    Args:
        img: working uint8 image (HxW or HxWx3) used only for shape reference.
        phi_regions: list of regions produced by matcher. Each region should
                     contain 'merged_mask' (HxW, uint8 or boolean).
        pad: integer pixel pad applied before morphological ops (not implemented
             per-region; global smoothing uses morphological kernel).
        min_area_px: remove components smaller than this many pixels.
        dilate_iter: number of dilation iterations to smooth/bridge strokes.
        erode_iter: number of erosion iterations applied after dilation.
        max_mask_fraction: safety cap — if mask covers more than this fraction
                           of the image, largest components are kept until under cap.
        return_debug: if True, return a simple debug overlay (rgb) as second return.

    Returns:
        (mask (HxW uint8 binary), debug_overlay or None)
    """
    if img is None:
        raise ValueError("img required")
    H, W = img.shape[:2]

    final = np.zeros((H, W), dtype=np.uint8)

    # union of all region masks
    for r in (phi_regions or []):
        m = r.get("merged_mask")
        if m is None:
            continue
        bm = _to_binary(m)
        if bm is None:
            continue
        # if mask shape mismatches image, try to resize nearest
        if bm.shape != (H, W):
            try:
                bm = cv2.resize(bm.astype("uint8"), (W, H), interpolation=cv2.INTER_NEAREST)
                bm = (bm > 0).astype(np.uint8)
            except Exception:
                _logger.exception("mask_merge: failed to resize region mask; skipping region")
                continue
        final = np.logical_or(final, bm)

    final = final.astype(np.uint8)

    # Small morphological smoothing (helps to join stroke fragments)
    if dilate_iter > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        final = cv2.dilate(final.astype(np.uint8), kernel, iterations=dilate_iter)
    if erode_iter > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        final = cv2.erode(final.astype(np.uint8), kernel, iterations=erode_iter)

    # Remove tiny islands
    final = _remove_small_components(final, min_area_px)

    # Safety: do not allow mask to cover huge portion of image
    final = _enforce_max_fraction(final, max_mask_fraction)

    # final normalization to 0/1 uint8
    final = (final > 0).astype(np.uint8)

    debug_img = None
    if return_debug:
        # create RGB overlay: original (gray->3ch) + mask in red
        try:
            if img.ndim == 2:
                base = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            else:
                base = img.copy()
            overlay = base.copy()
            # if final is 0/1 -> scale to 255 for coloring
            overlay[final == 1] = (0, 0, 255)  # red
            debug_img = cv2.addWeighted(base, 0.7, overlay, 0.3, 0)
        except Exception:
            _logger.exception("mask_merge: failed to build debug overlay")
            debug_img = None

    if return_debug:
        return final, debug_img
    return final, None
