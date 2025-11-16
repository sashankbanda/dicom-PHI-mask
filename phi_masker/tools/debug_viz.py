"""
debug_viz.py

Utility functions to visualize intermediate OCR detections, masks,
and PHI regions during development.

Used ONLY for debugging. Safe to disable in production.

Outputs:
    - boxes overlays
    - region overlays
    - stroke_mask composites
    - final mask overlays
"""

from __future__ import annotations

import numpy as np
import cv2
from typing import List, Dict, Any
from pathlib import Path


def save_boxes(img: np.ndarray, detections: List[Dict[str, Any]], out_path: Path):
    """Draw bounding boxes for OCR detections."""
    if img.ndim == 2:
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        canvas = img.copy()

    for det in detections:
        box = det.get("box")
        if not box:
            continue
        pts = np.array(box, dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        text = det.get("text", "")
        x, y = pts[0]
        cv2.putText(
            canvas, text[:20], (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1
        )

    cv2.imwrite(str(out_path), canvas)


def save_mask(mask: np.ndarray, out_path: Path):
    """Save 0/1 or 0/255 mask as PNG."""
    m = mask.astype(np.uint8)
    if m.max() == 1:
        m = m * 255
    cv2.imwrite(str(out_path), m)


def save_overlay(img: np.ndarray, mask: np.ndarray, out_path: Path):
    """Overlay red mask over the base image."""
    if img.ndim == 2:
        base = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        base = img.copy()

    mask_rgb = np.zeros_like(base)
    mask_rgb[:, :, 2] = mask.astype(np.uint8) * 255  # red channel

    overlay = cv2.addWeighted(base, 0.7, mask_rgb, 0.3, 0)
    cv2.imwrite(str(out_path), overlay)


def save_regions(img: np.ndarray, regions: List[Dict[str, Any]], out_path: Path):
    """Draw each PHI region mask as a bounding box."""
    if img.ndim == 2:
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        canvas = img.copy()

    for r in regions:
        merged = r.get("merged_mask")
        if merged is None:
            continue

        ys, xs = np.where(merged > 0)
        if len(xs) == 0:
            continue

        x1, y1 = int(xs.min()), int(ys.min())
        x2, y2 = int(xs.max()), int(ys.max())

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)

        label = r.get("label", "")
        cv2.putText(
            canvas, label, (x1, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
        )

    cv2.imwrite(str(out_path), canvas)
