"""
matcher.py

Fuzzy PHI label–value grouping.

Input:
    stroke_masks = [
        {
            "mask": np.ndarray (HxW, uint8),
            "box": 4-point polygon,
            "text": "Patient",
        },
        ...
    ]

Output:
    regions = [
        {
            "label": "patientid",
            "words": [ word_dicts... ],
            "merged_mask": np.ndarray (HxW, uint8),
        },
        ...
    ]
"""

from __future__ import annotations

import re
import numpy as np
from typing import List, Dict, Any
import difflib

# try fuzzy library
try:
    from rapidfuzz import fuzz
    _HAS_RAPIDFUZZ = True
except Exception:
    _HAS_RAPIDFUZZ = False


# ============================================================
# Load PHI keywords from config/phi_keywords.yaml
# ============================================================

import yaml
from pathlib import Path

CONFIG_PATH = Path("config/phi_keywords.yaml")
if CONFIG_PATH.exists():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        RAW_KEYWORDS = yaml.safe_load(f)
else:
    RAW_KEYWORDS = []  # fallback


# Normalize YAML:
# Convert list of strings or {label: ""} into a flat set of canonical labels.
CANONICAL = []

for item in RAW_KEYWORDS:
    if isinstance(item, str):
        CANONICAL.append(item.lower().strip())
    elif isinstance(item, dict):
        for k in item.keys():
            CANONICAL.append(k.lower().strip())

CANONICAL = list(sorted(set(CANONICAL)))

# manually-add synonyms (these greatly improve real-world accuracy)
_MANUAL_SYNONYMS = {
    "patientid": ["pid", "ptid", "patient id", "pat id", "patient#"],
    "name": ["pt name", "patient name", "nm", "nm:", "fullname"],
    "dob": ["date of birth", "d.o.b", "birthdate"],
    "sex": ["gender"],
    "age": ["patient age"],
    "accession": ["acc", "accno", "accession no", "accession number"],
    "studyid": ["study id", "study number"],
    "mrn": ["medical record", "mr#", "record number"],
}

# build flattened fuzzy lookup
FUZZY_LOOKUP = {}

for key in CANONICAL:
    FUZZY_LOOKUP.setdefault(key, []).append(key)

for k, syns in _MANUAL_SYNONYMS.items():
    for s in syns:
        FUZZY_LOOKUP.setdefault(k, []).append(s.lower())


# ============================================================
# Helpers
# ============================================================

def _clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def _fuzzy_score(a: str, b: str) -> int:
    if _HAS_RAPIDFUZZ:
        return fuzz.token_set_ratio(a, b)
    else:
        return int(difflib.SequenceMatcher(None, a, b).ratio() * 100)


FUZZY_THRESHOLD = 80  # adjust depending on your OCR quality


def _match_keyword(word: str) -> str | None:
    """Return canonical label if word fuzzily matches."""
    w = _clean_text(word)
    if not w:
        return None

    best_label = None
    best_score = 0

    for label, variants in FUZZY_LOOKUP.items():
        for v in variants:
            sc = _fuzzy_score(w, v)
            if sc > best_score and sc >= FUZZY_THRESHOLD:
                best_score = sc
                best_label = label

    return best_label


def _xy_from_box(box):
    """Convert 4-point polygon box → simple bbox (x1,y1,x2,y2)."""
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def _on_same_line(b1, b2, y_tol=0.6) -> bool:
    """Check if two words are roughly on the same text line."""
    _, y1a, _, y1b = b1
    _, y2a, _, y2b = b2
    h1 = y1b - y1a
    h2 = y2b - y2a

    overlap = min(y1b, y2b) - max(y1a, y2a)
    return overlap > y_tol * min(h1, h2)


def _close_x(b1, b2, max_gap=80) -> bool:
    """Check if b2 is to the right of b1 with small gap."""
    x1a, _, x1b, _ = b1
    x2a, _, _, _ = b2
    return 0 <= (x2a - x1b) <= max_gap


def _mask_union(mask_list: List[np.ndarray]) -> np.ndarray:
    if not mask_list:
        return None
    out = np.zeros_like(mask_list[0], dtype=np.uint8)
    for m in mask_list:
        out = np.logical_or(out, m)
    return (out * 255).astype(np.uint8)


def _is_value_text(s: str) -> bool:
    """Rough heuristic for value: numbers, dates, mixed tokens."""
    s = s.strip()
    if not s:
        return False
    # looks like date
    if re.match(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}", s):
        return True
    # mostly digits
    if sum(c.isdigit() for c in s) >= max(3, len(s)//2):
        return True
    return False


# ============================================================
# Main API
# ============================================================

def find_phi_regions(stroke_masks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Input: stroke_masks = [{mask, box, text}, ...]
    Output: list of region dicts:
        {
            "label": canonical_label,
            "words": [word_dicts...],
            "merged_mask": NP array
        }
    """

    # Step 1: annotate each with canonical label guess
    for w in stroke_masks:
        w["clean"] = _clean_text(w["text"])
        w["label_guess"] = _match_keyword(w["clean"])
        w["bbox"] = _xy_from_box(w["box"])

    # Step 2: First pass — build regions starting from label words
    regions = []

    for w in stroke_masks:
        if not w["label_guess"]:
            continue

        label = w["label_guess"]
        region_words = [w]

        # Try to attach value word to the right, same line
        for other in stroke_masks:
            if other is w:
                continue
            if _on_same_line(w["bbox"], other["bbox"]) and _close_x(w["bbox"], other["bbox"]):
                # must look like value
                if not other["label_guess"] and _is_value_text(other["text"]):
                    region_words.append(other)

        merged = _mask_union([x["mask"] for x in region_words])

        regions.append({
            "label": label,
            "words": region_words,
            "merged_mask": merged
        })

    if not regions:
        return []

    # Step 3: second pass — attach orphan values near existing regions
    # (e.g. OCR splits: "DOB" on left, "01/02/2001" on bottom-right)
    for w in stroke_masks:
        if w["label_guess"]:
            continue
        if not _is_value_text(w["text"]):
            continue

        for reg in regions:
            # if w close to any word in region vertically/horizontally, merge it
            for rw in reg["words"]:
                if _on_same_line(w["bbox"], rw["bbox"]) or _close_x(rw["bbox"], w["bbox"], max_gap=120):
                    reg["words"].append(w)
                    reg["merged_mask"] = _mask_union([x["mask"] for x in reg["words"]])
                    break

    # Step 4: merge overlapping regions (labels close to each other)
    out = []
    used = set()

    for i, r in enumerate(regions):
        if i in used:
            continue
        merged_region = r
        for j, r2 in enumerate(regions):
            if i == j or j in used:
                continue
            # simple overlap check between bounding boxes of merged masks
            m1 = merged_region["merged_mask"]
            m2 = r2["merged_mask"]
            if np.logical_and(m1, m2).any():
                merged_region["words"].extend(r2["words"])
                merged_region["merged_mask"] = _mask_union([m1, m2])
                used.add(j)
        out.append(merged_region)

    return out
