# phi_masker/detectors/paddle_detector.py
from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
import logging

_logger = logging.getLogger("paddle_detector")

try:
    from paddleocr import PaddleOCR
except Exception:
    PaddleOCR = None

# singleton
_OCR_ENGINE = None

def _init_engine(lang: str = "en"):
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE

    if PaddleOCR is None:
        _logger.warning("paddleocr not installed; paddle detector disabled.")
        raise RuntimeError("paddleocr missing")

    # initialise with CPU unless GPU explicitly available and desired
    try:
        _logger.info("Initializing PaddleOCR (CPU-mode recommended for portability)")
        _OCR_ENGINE = PaddleOCR(lang=lang, use_gpu=False, enable_mkldnn=False)
        return _OCR_ENGINE
    except Exception as e:
        _logger.exception("Failed to init PaddleOCR: %s", e)
        _OCR_ENGINE = None
        raise

def _normalize_conf(conf_val):
    try:
        c = float(conf_val)
    except Exception:
        return 0.0
    # Paddle might return 0..1 or 0..100
    if c > 1.0:
        c = c / 100.0
    return max(0.0, min(1.0, c))

def detect(img: np.ndarray) -> List[Dict[str, Any]]:
    """Detect using PaddleOCR. Returns list of {box, text, conf}"""
    if img is None:
        return []

    if PaddleOCR is None:
        return []

    ocr = _init_engine()

    # Convert to BGR if needed; paddle expects color image
    try:
        if img.ndim == 2:
            img_bgr = np.stack([img, img, img], axis=-1)
        else:
            img_bgr = img
    except Exception:
        img_bgr = img

    try:
        # ocr.ocr returns list of lines: [ [ [pt..], (text, conf) ], ... ]
        raw = ocr.ocr(img_bgr, cls=False)
    except Exception as e:
        _logger.exception("PaddleOCR inference failed: %s", e)
        return []

    out = []
    for line in raw:
        try:
            box = line[0]  # list of 4 pts
            txt = line[1][0] if len(line) > 1 and isinstance(line[1], (list, tuple)) else ""
            conf = 0.0
            try:
                conf = _normalize_conf(line[1][1])
            except Exception:
                conf = 0.0

            if not txt or not txt.strip():
                continue

            out.append({"box": [(float(x), float(y)) for x, y in box], "text": txt.strip(), "conf": conf})
        except Exception:
            continue

    return out
