# phi_masker/detectors/tesseract_detector.py
from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
import cv2
import logging

_logger = logging.getLogger("tesseract_detector")

try:
    import pytesseract
except Exception:
    pytesseract = None

def _norm_conf(conf_str):
    try:
        c = float(conf_str)
    except Exception:
        return 0.0
    # Tesseract typically returns 0..100 (or -1 for unknown)
    if c < 0:
        return 0.0
    if c > 1.0:
        c = c / 100.0
    return max(0.0, min(1.0, c))

def detect(img: np.ndarray) -> List[Dict[str, Any]]:
    """Word-level detection using Tesseract. Returns list of {box, text, conf}."""
    if img is None:
        return []

    if pytesseract is None:
        _logger.warning("pytesseract not available; tesseract detector disabled.")
        return []

    # ensure grayscale
    try:
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
    except Exception:
        gray = img

    # ask for word-level data
    try:
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
    except Exception as e:
        _logger.exception("Tesseract image_to_data failed: %s", e)
        return []

    out = []
    n = len(data.get("text", []))
    for i in range(n):
        txt = data.get("text", [None]*n)[i]
        if txt is None:
            continue
        txt = str(txt).strip()
        if not txt:
            continue

        try:
            conf = _norm_conf(data.get("conf", [0]*n)[i])
        except Exception:
            conf = 0.0

        try:
            left = int(data.get("left", [0]*n)[i])
            top = int(data.get("top", [0]*n)[i])
            w = int(data.get("width", [0]*n)[i])
            h = int(data.get("height", [0]*n)[i])
        except Exception:
            continue

        box = [(left, top), (left + w, top), (left + w, top + h), (left, top + h)]
        out.append({"box": box, "text": txt, "conf": conf})

    return out
