"""
audit_logger.py

Logs which regions were masked. Removes any fields that cannot
be serialized (such as bytes). Writes one JSON object per line.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
from datetime import datetime

AUDIT_DIR = Path("logs")
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = AUDIT_DIR / "audit_log.jsonl"


def _safe_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Return a JSON-serializable subset of meta (drop bytes etc.)."""
    safe = {}
    for k, v in (meta or {}).items():
        if v is None:
            safe[k] = None
        elif isinstance(v, (str, int, float, bool)):
            safe[k] = v
        elif isinstance(v, (list, dict)):
            try:
                json.dumps(v)
                safe[k] = v
            except Exception:
                # skip non-serializable list/dict content
                continue
        else:
            # drop bytes, numpy arrays, and other binary objects
            continue
    return safe


def log(meta: Dict[str, Any], phi_regions: List[Dict[str, Any]]):
    """Append a JSON line summarizing masked regions."""
    entry = {
        "time": datetime.utcnow().isoformat() + "Z",
        "meta": _safe_meta(meta),
        "regions": []
    }

    for r in (phi_regions or []):
        # keep the summary small and serializable
        entry["regions"].append({
            "label": r.get("label"),
            "words": [w.get("text") for w in r.get("words", [])],
            # box not included here to keep logs compact — can add if needed
        })

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    return LOG_FILE
