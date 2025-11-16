# label + value grouping logic
"""
matcher.py

Takes stroke-mask detections and OCR outputs and decides which
regions contain PHI. It loads PHI keywords and groups label + value
words based on horizontal alignment and proximity.

Input to matcher:
    stroke_masks = [
        {
            'mask': binary_mask (H x W),
            'box': [(x1,y1),(x2,y2),(x3,y3),(x4,y4)],
            'text': 'Name'
        },
        ...
    ]

Output:
    phi_regions = [
        {
            'merged_mask': binary_mask,
            'words': [list of word entries],
            'label': 'name'
        }
    ]
This is one of the core brains of the PHI masking pipeline.
It now correctly:

loads your PHI keyword list

normalizes text

identifies label words

groups neighboring value words

merges their masks

outputs clean PHI regions for masking
"""
from __future__ import annotations

import yaml
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import re
import logging

_logger = logging.getLogger("matcher")

# ------------------------------------------------------------
# Load PHI keywords
# ------------------------------------------------------------
KEYWORDS = set()

_keywords_path = Path(__file__).resolve().parent.parent / "config" / "phi_keywords.yaml"
if _keywords_path.exists():
    try:
        data = yaml.safe_load(_keywords_path.read_text())
        for k in data.get("keywords", []):
            KEYWORDS.add(k.strip().lower())
    except Exception as e:
        _logger.warning(f"Failed to load PHI keywords: {e}")
else:
    _logger.warning("phi_keywords.yaml not found — matcher will mask nothing.")

# regex helpers
_date_re = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")
_id_re = re.compile(r"\b[A-Za-z0-9]{4,}\b")

# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------
def _box_to_xyxy(box: List[Any]):
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def _on_same_line(b1, b2, y_tol=0.6):
    _, y1_top, _, y1_bot = b1
    _, y2_top, _, y2_bot = b2
    h1 = y1_bot - y1_top + 1
    h2 = y2_bot - y2_top + 1

    # y-overlap ratio
    y_overlap = min(y1_bot, y2_bot) - max(y1_top, y2_top)
    if y_overlap <= 0:
        return False

    return y_overlap > y_tol * min(h1, h2)


def _close_x(b1, b2, max_gap=60):
    x1_left, _, x1_right, _ = b1
    x2_left, _, x2_right, _ = b2
    # b2 is right of b1 or vice versa
    gap1 = x2_left - x1_right
    gap2 = x1_left - x2_right
    gap = min(abs(gap1), abs(gap2))
    return gap < max_gap

# ------------------------------------------------------------
# Main logic
# ------------------------------------------------------------
def find_phi_regions(stroke_masks: List[Dict[str, Any]]):
    """
    Given stroke-level detections, determine which regions contain PHI.
    """
    phi_regions = []

    # normalize entries
    words = []
    for wm in stroke_masks:
        text = (wm.get("text") or "").strip().lower()
        if not text:
            continue
        box_xyxy = _box_to_xyxy(wm.get("box"))
        words.append({"mask": wm["mask"], "box": box_xyxy, "text": text})

    if not words:
        return []

    # find label words
    label_words = []
    for w in words:
        t = w["text"]
        # exact match or keyword present in text
        if t in KEYWORDS or any(k in t for k in KEYWORDS):
            label_words.append(w)
            continue

        # date / id pattern catchers
        if _date_re.search(t) or _id_re.search(t):
            label_words.append(w)
            continue

    if not label_words:
        return []

    used = set()

    for label in label_words:
        if id(label) in used:
            continue

        # group candidate
        group = [label]
        lx1, ly1, lx2, ly2 = label["box"]

        # find neighbors on same line and close in x
        for w in words:
            if w is label:
                continue
            if id(w) in used:
                continue

            if _on_same_line(label["box"], w["box"]) and _close_x(label["box"], w["box"]):
                group.append(w)
                used.add(id(w))

        used.add(id(label))

        # merge masks
        merged = None
        for g in group:
            m = g["mask"]
            if merged is None:
                merged = m.copy()
            else:
                merged = np.logical_or(merged, m)

        phi_regions.append({"merged_mask": merged.astype(np.uint8), "words": group, "label": label["text"]})

    return phi_regions
