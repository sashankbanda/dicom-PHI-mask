"""
paddle_detector.py

Wrapper around PaddleOCR to provide a simple `detect(img)` function.

- Expects `img` as a numpy uint8 image (grayscale or BGR).
- Returns a list of detections: each detection is a dict with keys:
    - 'box': list of 8 numbers (4 xy pairs)
    - 'text': recognized text
    - 'conf': confidence (float 0–1)

Paddle is forced to run on CPU to avoid cuDNN/CUDA errors on Windows.
"""

from __future__ import annotations

from typing import List, Dict, Any
import numpy as np
import logging

try:
    from paddleocr import PaddleOCR
except Exception:
    PaddleOCR = None

_logger = logging.getLogger("paddle_detector")

# Singleton engine
_OCR_ENGINE = None


def _init_engine(lang: str = "en"):
    """Initialize and cache PaddleOCR engine (CPU mode only)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE

    if PaddleOCR is None:
        _logger.error("paddleocr not installed. Install with `pip install paddleocr`.")
        raise RuntimeError("paddleocr not available")

    try:
        _logger.info("Initializing PaddleOCR on CPU (GPU disabled)")
        _OCR_ENGINE = PaddleOCR(
            lang=lang,
            use_gpu=False,
            use_angle_cls=False,          # deprecated, keep off
            use_textline_orientation=False
        )
    except Exception as e:
        _logger.exception(f"Failed to init PaddleOCR: {e}")
        raise

    return _OCR_ENGINE


def detect(img: np.ndarray) -> List[Dict[str, Any]]:
    """Detect text regions and return boxes + recognized text.

    Args:
        img: uint8 numpy image (H x W or H x W x 3)

    Returns:
        List of detections with keys 'box', 'text', 'conf'.
    """
    if img is None:
        return []

    ocr = _init_engine()

    # Convert grayscale → BGR
    if img.ndim == 2:
        img_bgr = np.stack([img, img, img], axis=-1)
    else:
        img_bgr = img

    # Run OCR
    try:
        # cls=False (do not run angle classifier) — faster and avoids extra model loads
        result = ocr.ocr(img_bgr, cls=False)
    except Exception:
        _logger.exception("PaddleOCR failed during ocr() call")
        return []

    detections: List[Dict[str, Any]] = []

    for line in result:
        try:
            box = line[0]      # 4 corner points
            text = line[1][0]
            conf = float(line[1][1])

            if conf > 1.0:
                conf = conf / 100.0

            detections.append({"box": box, "text": text, "conf": conf})
        except Exception:
            continue

    return detections
