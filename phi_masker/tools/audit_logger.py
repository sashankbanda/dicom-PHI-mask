"""
audit_logger.py

Logs which regions were masked. Removes any fields that cannot
be serialized (such as bytes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
from datetime import datetime

AUDIT_DIR = Path("logs")
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = AUDIT_DIR / "audit_log.jsonl"


def log(meta: Dict[str, Any], phi_regions: List[Dict[str, Any]]):
    # Clean meta (remove non-serializable fields)
    safe_meta = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool, list, dict, type(None))):
            safe_meta[k] = v
        # drop bytes fields such as preview
        elif isinstance(v, bytes):
            continue

    entry = {
        "time": datetime.now().isoformat(),
        "file": safe_meta.get("file"),
        "message": safe_meta.get("message"),
        "regions": []
    }

    # Add PHI regions summary
    for r in phi_regions:
        entry["regions"].append({
            "label": r.get("label"),
            "text": r.get("text"),
            "box": r.get("box")
        })

    # Write to audit log file
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    return LOG_FILE
