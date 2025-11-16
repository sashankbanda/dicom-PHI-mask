# phi_masker/matcher.py
"""
PHI region matcher — rewritten for reliability.

Goals:
- Identify PHI labels using FULL TOKEN MATCHING, not substring matching.
- Support multi-word labels (institution name, patient name, claim number).
- Group broken OCR tokens on same line into meaningful phrases.
- Attach “value words” to the right-hand side of a label phrase.
- Build a tight region mask merging all stroke masks for label + value.
- Return clean structured regions:
    {
        "label": "institution name",
        "words": [...],
        "merged_mask": np.uint8 mask
    }
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
import numpy as np
import yaml
from pathlib import Path
import re
import logging

_logger = logging.getLogger("matcher")

# -------------------------------
# Load keyword list (lowercased)
# -------------------------------
KEYWORDS = set()
_keywords_path = Path(__file__).resolve().parent.parent / "config" / "phi_keywords.yaml"

if _keywords_path.exists():
    try:
        data = yaml.safe_load(_keywords_path.read_text())
        for k in data.get("keywords", []):
            KEYWORDS.add(k.strip().lower())
    except Exception as e:
        _logger.warning("Failed to load PHI keywords file: %s", e)
else:
    _logger.warning("PHI keyword file missing — nothing will be matched.")


# -------------------------------
# Regex helpers for dates, IDs
# -------------------------------
DATE_RE = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b")
LONG_ID_RE = re.compile(r"\b[A-Za-z0-9]{6,}\b")


# -------------------------------
# Utility helpers
# -------------------------------
def _box_xyxy(box)->Tuple[int,int,int,int]:
    xs=[p[0] for p in box]
    ys=[p[1] for p in box]
    return min(xs),min(ys),max(xs),max(ys)


def _same_line(b1,b2, y_tol_ratio=0.65)->bool:
    x1,y1,x2,y2=b1
    x3,y3,x4,y4=b2
    h1=y2-y1+1
    h2=y4-y3+1
    overlap=min(y2,y4)-max(y1,y3)
    if overlap<=0: 
        return False
    return overlap>y_tol_ratio*min(h1,h2)


def _left_of(b1,b2,max_gap=200)->bool:
    # true if b2 is to the right of b1 with reasonable spacing
    x1,y1,x2,y2=b1
    x3,y3,x4,y4=b2
    return (x3 - x2) >= 0 and (x3 - x2) < max_gap


def _tokenize(text:str)->List[str]:
    # split by non-letters/numbers, lowercase
    return [t for t in re.split(r"[^A-Za-z0-9]+", text.lower()) if t]


def _is_keyword_token(tok:str)->bool:
    """Only match FULL TOKEN, never substring."""
    return tok in KEYWORDS


def _looks_like_label(tokens:List[str])->bool:
    """Multi-word detection: 
    A phrase is considered a PHI label if ANY token is a known keyword,
    OR if phrase looks like a known pattern: 'institution name', 'patient name',
    'claim number', 'date of birth', etc."""
    if any(t in KEYWORDS for t in tokens):
        return True

    phrase = " ".join(tokens)

    # common patterns
    patterns = [
        r"patient name",
        r"institution name",
        r"hospital name",
        r"referring physician",
        r"claim number",
        r"policy number",
        r"date of birth",
        r"dob",
        r"mrn",
        r"patientid",
        r"accession number"
    ]
    for p in patterns:
        if re.search(p, phrase):
            return True

    return False


# -------------------------------
# Main logic
# -------------------------------
def find_phi_regions(stroke_masks: List[Dict[str, Any]]):
    """
    Input:
        stroke_masks: [
            {"mask":..., "box":[(x,y),...], "text":"raw ocr text"},
            ...
        ]

    Output:
        List of regions with:
            - merged_mask
            - words (list of {text, box})
            - label (string)
    """
    if not stroke_masks:
        return []

    # Step 1: Normalize and tokenize detections
    words=[]
    for w in stroke_masks:
        raw = (w.get("text") or "").strip()
        if not raw:
            continue
        tokens = _tokenize(raw)
        if not tokens:
            continue
        box = _box_xyxy(w["box"])
        words.append({
            "tokens": tokens,
            "raw": raw,
            "box": box,
            "mask": w["mask"]
        })

    if not words:
        return []

    # Step 2: Group words by line (horizontal clusters)
    # Sort by y coordinate
    words_sorted = sorted(words, key=lambda x: x["box"][1])
    lines=[]

    for w in words_sorted:
        placed=False
        for line in lines:
            # check if belongs to same line cluster
            if any(_same_line(w["box"], lw["box"]) for lw in line):
                line.append(w)
                placed=True
                break
        if not placed:
            lines.append([w])

    # Step 3: Inside each line, sort by x (reading order)
    for ln in lines:
        ln.sort(key=lambda w: w["box"][0])

    # Step 4: Detect label phrases inside each line
    phi_regions=[]
    used=set()   # track which items got grouped

    for ln in lines:
        # build phrases by small x-gap
        # Example: ["institution", "name:", "scott", "community", "hospital"]
        # → label phrase: tokens that look like PHI keywords
        n = len(ln)
        i = 0
        while i < n:
            w = ln[i]
            if id(w) in used:
                i += 1
                continue

            # Is this word (or multi-word group) a label?
            # Try to expand rightwards into multi-token label
            label_group=[w]
            label_tokens=list(w["tokens"])
            j = i + 1
            while j < n:
                # If close and on same line, possible phrase extension
                if _left_of(label_group[-1]["box"], ln[j]["box"], max_gap=120):
                    label_tokens += ln[j]["tokens"]
                    label_group.append(ln[j])
                    j += 1
                    continue
                break

            # Check if this phrase looks like a PHI label
            if not _looks_like_label(label_tokens):
                i = j
                continue

            # Mark label words as used
            for w2 in label_group:
                used.add(id(w2))

            # Step 5: Attach value words (to the right)
            value_group=[]
            k = j
            while k < n:
                if _left_of(label_group[-1]["box"], ln[k]["box"], max_gap=160):
                    # Check it's on same line
                    if _same_line(label_group[0]["box"], ln[k]["box"]):
                        value_group.append(ln[k])
                        used.add(id(ln[k]))
                        k += 1
                        continue
                break

            # Build merged mask
            mask=None
            for w2 in label_group + value_group:
                if mask is None:
                    mask = w2["mask"].copy()
                else:
                    mask = np.logical_or(mask, w2["mask"])

            # Save region
            phi_regions.append({
                "label": " ".join(label_tokens),
                "words": [
                    {"text": ww["raw"], "box": ww["box"]} for ww in (label_group + value_group)
                ],
                "merged_mask": mask.astype(np.uint8)
            })

            i = k

    return phi_regions
