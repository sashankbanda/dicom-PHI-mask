# phi_masker/detectors/utils.py
"""
Utility functions used by detectors/__init__.py

Provides:
- box_to_xyxy
- compute_iou
- nms
- merge_detections  (used by detect_all)
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
import numpy as np


# ------------------------------------------------------------
# Box helpers
# ------------------------------------------------------------
def box_to_xyxy(box: List[Tuple[float, float]]) -> Tuple[int, int, int, int]:
    """Convert 4-point quad box to (xmin, ymin, xmax, ymax)."""
    xs = [int(round(p[0])) for p in box]
    ys = [int(round(p[1])) for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def xyxy_to_box(xmin: int, ymin: int, xmax: int, ymax: int) -> List[Tuple[int, int]]:
    """Convert xmin,ymin,xmax,ymax back to quad box."""
    return [
        (xmin, ymin),
        (xmax, ymin),
        (xmax, ymax),
        (xmin, ymax),
    ]


# ------------------------------------------------------------
# IoU + NMS
# ------------------------------------------------------------
def compute_iou(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0

    return inter_area / union



def nms(dets: List[Dict[str, Any]], iou_thresh=0.45) -> List[Dict[str, Any]]:
    """Standard non-max suppression based on confidence."""
    if not dets:
        return []

    dets_sorted = sorted(dets, key=lambda d: d.get("conf", 0.0), reverse=True)
    keep = []

    while dets_sorted:
        best = dets_sorted.pop(0)
        keep.append(best)

        new_list = []
        for d in dets_sorted:
            iou = compute_iou(best["xy"], d["xy"])
            if iou < iou_thresh:
                new_list.append(d)

        dets_sorted = new_list

    return keep


# ------------------------------------------------------------
# Merge Paddle + Tesseract detections
# ------------------------------------------------------------
def merge_detections(detections: List[Dict[str, Any]], iou_thresh: float = 0.45) -> List[Dict[str, Any]]:
    """
    Clean + fuse detections from both engines.

    Output format required by pipeline:
        {"box": [(x,y),...4], "text": str, "conf": float}

    Strategy:
        1. Filter invalid dets
        2. Convert to xyxy form
        3. NMS to remove duplicates
        4. Keep original text (no risky concatenation)
    """

    if not detections:
        return []

    clean = []
    for d in detections:
        box = d.get("box")
        txt = str(d.get("text", "")).strip()
        if not box:
            continue
        if txt == "":
            continue

        xy = box_to_xyxy(box)
        conf = float(d.get("conf", 0.0))
        conf = max(0.0, min(1.0, conf))

        clean.append({"xy": xy, "box": box, "text": txt, "conf": conf})

    if not clean:
        return []

    # NMS
    kept = nms(clean, iou_thresh=iou_thresh)

    # Convert back to final expected format
    out = []
    for d in kept:
        out.append({
            "box": d["box"],       # original quad box
            "text": d["text"],     # raw text
            "conf": d["conf"],     # 0–1 confidence
        })

    return out
