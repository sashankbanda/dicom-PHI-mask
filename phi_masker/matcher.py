"""
matcher.py (v3) — robust PHI label/value finder

Goals:
 - detect PHI labels even when OCR is noisy (colon, fuzzy, multi-box)
 - attach values (same-line, multi-word, next-line continuation)
 - avoid footer heuristics; only mask when label/value relationship is found
 - return regions with 'label', 'words', 'merged_mask' (0/1 uint8)
"""

from __future__ import annotations
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
import logging
from difflib import SequenceMatcher

# optional fast fuzzy lib
try:
    from rapidfuzz import fuzz
    _HAS_RF = True
except Exception:
    _HAS_RF = False

_logger = logging.getLogger("matcher_v3")

# load configured keywords (optional)
CFG_PATH = Path("config/phi_keywords.yaml")
RAW_KEYWORDS = []
if CFG_PATH.exists():
    try:
        import yaml
        raw = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "keywords" in raw:
            RAW_KEYWORDS = raw["keywords"]
        elif isinstance(raw, list):
            RAW_KEYWORDS = raw
    except Exception:
        RAW_KEYWORDS = []

# fallback canonical keywords
FALLBACK_KEYS = [
    "patient", "patientid", "name", "dob", "dateofbirth",
    "mrn", "medicalrecord", "studydate", "study", "institution",
    "id", "age", "sex", "accession", "acc", "report"
]

# build canonical map: canonical_label -> variants
CANONICAL = {}
for k in RAW_KEYWORDS:
    try:
        if isinstance(k, str):
            key = re.sub(r"[^a-z0-9]", "", k.lower())
            if key:
                CANONICAL.setdefault(key, []).append(k.lower())
    except Exception:
        continue
for k in FALLBACK_KEYS:
    CANONICAL.setdefault(k, []).append(k)

# flatten for fuzzy checks: (label, variant)
FLAT_VARIANTS = []
for label, variants in CANONICAL.items():
    for v in variants:
        FLAT_VARIANTS.append((label, str(v).lower()))

# tuning params
FUZZY_THRESHOLD = 45.0   # 0..100, tolerant to OCR noise
MIN_JOIN_WORDS = 3       # when collecting value words, max number to grab rightwards (prevents runaway)
SAME_LINE_Y_TOL = 0.6
CLOSE_X_MAX_GAP = 160    # px gap considered "close" horizontally
NEXT_LINE_Y_GAP = 50     # px vertical allowance for continuation
MAX_CONT_LINES = 2       # how many subsequent lines to look for value continuation

_date_re = re.compile(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b")
_digits_re = re.compile(r"\d")

# ---------------- helpers ----------------

def _clean_text(s: str) -> str:
    if s is None:
        return ""
    s2 = str(s).lower().strip()
    s2 = re.sub(r"[^a-z0-9:\/\-\s]", "", s2)
    return s2.strip()

def _fuzzy_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if _HAS_RF:
        try:
            return float(fuzz.token_set_ratio(a, b))
        except Exception:
            pass
    # fallback
    return float(SequenceMatcher(None, a, b).ratio() * 100.0)

def _bbox_xyxy_from_box(box):
    xs = [int(round(p[0])) for p in box]
    ys = [int(round(p[1])) for p in box]
    return min(xs), min(ys), max(xs), max(ys)

def _on_same_line(b1, b2, y_tol=SAME_LINE_Y_TOL):
    _, y1a, _, y1b = b1
    _, y2a, _, y2b = b2
    h1 = max(1, y1b - y1a)
    h2 = max(1, y2b - y2a)
    overlap = min(y1b, y2b) - max(y1a, y2a)
    if overlap <= 0:
        return False
    return overlap > y_tol * min(h1, h2)

def _close_x(b_left, b_right, max_gap=CLOSE_X_MAX_GAP):
    x1a, _, x1b, _ = b_left
    x2a, _, x2b, _ = b_right
    # gap from right edge of left box to left edge of right box
    gap = x2a - x1b
    if gap < 0:
        # overlapping in x — consider close
        return True
    return gap <= max_gap

def _mask_union(masks: List[np.ndarray]) -> Optional[np.ndarray]:
    if not masks:
        return None
    out = np.zeros_like(masks[0], dtype=np.uint8)
    for m in masks:
        if m is None:
            continue
        try:
            bm = (m > 0).astype(np.uint8)
            out = np.logical_or(out, bm)
        except Exception:
            continue
    return (out > 0).astype(np.uint8)

def _looks_like_value(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if _date_re.search(t):
        return True
    digits = sum(ch.isdigit() for ch in t)
    if digits >= 3 or digits >= len(t)//2:
        return True
    # small alpha tokens like 'male' or 'f' or 'm'
    if t.isalpha() and len(t) <= 4:
        return True
    # typical names (letters and spaces, longer than 2)
    if len(t) > 1 and any(ch.isalpha() for ch in t):
        # but prefer to let grouping logic handle names
        return True
    return False

# ---------------- main API ----------------

def find_phi_regions(stroke_masks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Input: stroke_masks = [ {"mask": np.ndarray(H,W), "box": poly4, "text": "..."}, ... ]
    Output: list of regions:
      {
        "label": canonical_label or "unknown",
        "words": [ {"mask":..., "box":(x1,y1,x2,y2), "text": "..."} ],
        "merged_mask": np.ndarray(H,W) uint8
      }
    """
    if not stroke_masks:
        return []

    # build tokens with boxes & cleaned text
    tokens = []
    H = W = None
    for s in stroke_masks:
        m = s.get("mask")
        if m is None:
            continue
        if H is None:
            H, W = m.shape[:2]
        try:
            box = s.get("box")
            x1, y1, x2, y2 = _bbox_xyxy_from_box(box)
        except Exception:
            continue
        text = s.get("text", "") or ""
        clean = _clean_text(text)
        tokens.append({
            "mask": (m > 0).astype(np.uint8),
            "box": (x1, y1, x2, y2),
            "text": text,
            "clean": clean,
            "used": False,
        })

    if not tokens:
        return []

    regions: List[Dict[str, Any]] = []

    # index tokens by vertical order (top->bottom) to help grouping
    tokens = sorted(tokens, key=lambda t: (t["box"][1], t["box"][0]))

    # helper to canonicalize a label from a clean token
    def _canonical_label_from_text(tc: str) -> Optional[str]:
        best_label = None
        best_score = 0.0
        for label, variant in FLAT_VARIANTS:
            sc = _fuzzy_score(tc, variant)
            if sc > best_score:
                best_score = sc
                best_label = label
        if best_score >= FUZZY_THRESHOLD:
            return best_label
        return None

    n = len(tokens)
    for i, t in enumerate(tokens):
        if t["used"]:
            continue
        tc = t["clean"]

        # Strong anchor: contains colon -> treat as label regardless of fuzzy
        is_colon = ":" in tc
        label_candidate = None
        label_score = 0.0

        # Substring anchors (common keywords)
        for key in ["patient", "name", "dob", "dateofbirth", "study", "institution", "id", "mrn", "age", "accession"]:
            if key in tc:
                label_candidate = key
                label_score = 100.0
                break

        # Fuzzy match if not substring
        if label_candidate is None:
            label_candidate = _canonical_label_from_text(tc)
            if label_candidate:
                label_score = 80.0

        # If no label and no colon, skip for now (we'll catch values later)
        if not is_colon and not label_candidate:
            continue

        # we have an anchor (either colon or matched label). start grouping
        anchor_idx = i
        anchor_box = t["box"]
        group_idxs = [anchor_idx]

        # look to the right on same line for value words; collect up to MIN_JOIN_WORDS
        count_right = 0
        for j in range(i + 1, n):
            other = tokens[j]
            if other["used"]:
                continue
            obox = other["box"]
            # require same line roughly
            if _on_same_line(anchor_box, obox) and _close_x(anchor_box, obox):
                # attach likely values (or short tokens) — include even if not sure
                group_idxs.append(j)
                count_right += 1
                if count_right >= MIN_JOIN_WORDS:
                    break
            else:
                # if not same line but very close vertically (next-line continuation) attach if looks like value
                ay1, ay2 = anchor_box[1], anchor_box[3]
                by1, by2 = obox[1], obox[3]
                vertical_gap = by1 - ay2
                if 0 <= vertical_gap <= max(NEXT_LINE_Y_GAP, int((ay2 - ay1) * 1.5)):
                    if _looks_like_value(other["text"]):
                        group_idxs.append(j)
                        # allow only limited lines
                        # continue scanning next lines but avoid runaway
                        continue
                # stop scanning right when we encounter token far to the right but on later lines
                if by1 > ay2 + NEXT_LINE_Y_GAP:
                    break

        # Additionally, look leftwards to see if label is split across boxes (e.g., "Institution" then "Name:")
        # if the previous token is on same line and not used, and it looks like part of label (short alpha or contains letters), include it
        for j in range(i - 1, max(-1, i - 3), -1):
            if j < 0:
                break
            other = tokens[j]
            if other["used"]:
                continue
            if _on_same_line(other["box"], anchor_box) and not _looks_like_value(other["text"]):
                group_idxs.insert(0, j)

        # mark used and build region
        group_idxs = sorted(set(group_idxs))
        for idx in group_idxs:
            tokens[idx]["used"] = True

        words = []
        masks = []
        for idx in group_idxs:
            tok = tokens[idx]
            words.append({"mask": tok["mask"], "box": tok["box"], "text": tok["text"]})
            masks.append(tok["mask"])

        merged = _mask_union(masks)
        if merged is None:
            continue

        canonical_label = label_candidate or "unknown"
        regions.append({"label": canonical_label, "words": words, "merged_mask": merged})

    # SECOND PASS: attach standalone value-like tokens to nearest region (handles names split across lines)
    for i, t in enumerate(tokens):
        if t["used"]:
            continue
        if not _looks_like_value(t["text"]):
            continue
        # try attach to nearest region by vertical proximity or same-line
        attached = False
        for r in regions:
            for w in r["words"]:
                if _on_same_line(w["box"], t["box"]) or _close_x(w["box"], t["box"], max_gap=CLOSE_X_MAX_GAP):
                    r["words"].append({"mask": t["mask"], "box": t["box"], "text": t["text"]})
                    r["merged_mask"] = _mask_union([r["merged_mask"], t["mask"]])
                    attached = True
                    break
            if attached:
                break
        if attached:
            tokens[i]["used"] = True

    # FINAL MERGE: merge overlapping/adjacent regions
    out: List[Dict[str, Any]] = []
    used = set()
    for i, r in enumerate(regions):
        if i in used:
            continue
        base = r
        for j in range(i + 1, len(regions)):
            if j in used:
                continue
            r2 = regions[j]
            try:
                if np.logical_and(base["merged_mask"], r2["merged_mask"]).any():
                    base["words"].extend(r2["words"])
                    base["merged_mask"] = _mask_union([base["merged_mask"], r2["merged_mask"]])
                    used.add(j)
            except Exception:
                continue
        out.append(base)

    # normalize masks to uint8 0/1
    for r in out:
        m = r.get("merged_mask")
        if m is not None:
            r["merged_mask"] = (m > 0).astype(np.uint8)

    return out
