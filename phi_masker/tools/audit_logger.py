# phi_masker/tools/audit_logger.py
"""
Audit logging for PHI masking.

Writes JSON lines with complete, serializable,
and human-readable region summaries.

For each file:
    {
        "time": "2025-11-16T20:45:31",
        "file": "input_dicoms/xyz.dcm",
        "message": "Success",
        "regions": [
            {
                "label": "institution name",
                "words": [
                    {"text": "institution", "box": [x1,y1,x2,y2]},
                    {"text": "name:", "box": [x1,y1,x2,y2]},
                    {"text": "scott", "box": ...},
                    {"text": "community", "box": ...},
                    {"text": "hospital", "box": ...}
                ],
                "region_box": [min_x, min_y, max_x, max_y]
            }
        ]
    }
"""

from __future__ import annotations
from typing import List, Dict, Any
from pathlib import Path
from datetime import datetime
import json


AUDIT_DIR = Path("logs")
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = AUDIT_DIR / "audit_log.jsonl"


def _compute_region_extent(words: List[Dict[str, Any]]):
    """Compute the bounding box of the whole PHI region."""
    xs = []
    ys = []
    for w in words:
        box = w.get("box")
        if not box:
            continue
        x1, y1, x2, y2 = box
        xs.extend([x1, x2])
        ys.extend([y1, y2])
    if not xs or not ys:
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


def log(meta: Dict[str, Any], phi_regions: List[Dict[str, Any]]):
    """
    Write a single audit entry to audit_log.jsonl.
    Only simple JSON types are written (no bytes, no numpy arrays).
    """
    safe_meta = {}
    # Keep only simple types, drop bytes
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool, type(None), list, dict)):
            safe_meta[k] = v
        # skip bytes fields like preview_bytes
    
    entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "file": safe_meta.get("file"),
        "message": safe_meta.get("message"),
        "regions": []
    }

    # Serialize each PHI region
    for r in phi_regions:
        label = r.get("label", "")
        words = r.get("words", [])

        # words = list of {text, box}
        clean_words = []
        for w in words:
            try:
                clean_words.append({
                    "text": str(w.get("text", "")),
                    "box": list(map(int, w.get("box"))) if w.get("box") else None
                })
            except Exception:
                continue

        region_box = _compute_region_extent(clean_words)

        entry["regions"].append({
            "label": label,
            "words": clean_words,
            "region_box": region_box
        })

    # Write JSONL
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    return LOG_FILE
