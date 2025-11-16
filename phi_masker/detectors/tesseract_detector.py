"""
tesseract_detector.py

Fallback OCR using Tesseract. Provides `detect(img, min_conf=40, preprocess=True)`.

- img: uint8 HxW or HxWx3 (BGR) image
- Returns list of detections:
    {
      "box": [[x,y],[x2,y],[x2,y2],[x,y2]],   # 4 points (clockwise)
      "text": "recognized text",
      "conf": 0.0..1.0
    }

Notes:
- Uses pytesseract.image_to_data for word-level boxes.
- Applies optional lightweight preprocessing to improve faint/burnt-in text detection.
- Keeps API consistent with paddle_detector.detect().

---------------------
Quick notes & suggestions

min_conf default is 40 (Tesseract conf range 0–100). Adjust if you see too many false positives.

If your DICOMs contain tiny fonts or very faint text, set preprocess=True (default) and you can toggle adaptive threshold in _preprocess_for_tesseract.

If you want HOCR-level layout parsing instead of image_to_data, we can add that later, but image_to_data is reliable and fast for word boxes.

This function returns boxes as 4-point polygons which match the Paddle detector output format.
"""

from __future__ import annotations

import logging
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import cv2

try:
    import pytesseract
except Exception:
    pytesseract = None

_logger = logging.getLogger("tesseract_detector")


def _preprocess_for_tesseract(img: np.ndarray) -> np.ndarray:
    """
    Lightweight preprocessing to improve text visibility:
    - If color, convert to gray.
    - Apply CLAHE (adaptive histogram) to improve contrast.
    - Apply a mild bilateral filter to reduce noise.
    - Optionally adaptive thresholding can be enabled if needed.
    """
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    except Exception:
        # fallback: histogram equalization
        gray = cv2.equalizeHist(gray)

    # mild denoise while preserving edges
    gray = cv2.bilateralFilter(gray, d=5, sigmaColor=75, sigmaSpace=75)

    # optional adaptive threshold could be used for extremely faint text, commented out for now:
    # gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
    #                              cv2.THRESH_BINARY, 15, -8)

    return gray


def _xywh_to_polygon(x: int, y: int, w: int, h: int) -> List[List[int]]:
    """Return 4-point polygon (int) from x,y,w,h in clockwise order."""
    x1, y1 = int(x), int(y)
    x2, y2 = int(x + w), int(y + h)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def detect(img: np.ndarray, min_conf: float = 40.0, preprocess: bool = True) -> List[Dict[str, Any]]:
    """
    Detect words using Tesseract.

    Args:
        img: uint8 HxW or HxWx3 image
        min_conf: minimum confidence to keep a word (0-100). Default 40.
        preprocess: apply lightweight preprocessing to improve detection (default True)

    Returns:
        List of detections: {"box": polygon4, "text": text, "conf": float(0..1)}
    """
    if pytesseract is None:
        _logger.error("pytesseract not installed. Install via `pip install pytesseract`.")
        raise RuntimeError("pytesseract not available")

    if img is None:
        return []

    # prepare image for tesseract
    work = img.copy()
    if preprocess:
        try:
            work = _preprocess_for_tesseract(work)
        except Exception:
            _logger.exception("tesseract_detector: preprocessing failed, continuing with original image")
            work = img.copy()
    else:
        if work.ndim == 3:
            work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    # Tesseract expects an image; we pass grayscale or color depending on availability
    # Use pytesseract.image_to_data to get word-level results
    try:
        # Use OEM and PSM defaults but you can tweak via config if needed
        custom_oem_psm_config = r"--oem 3 --psm 6"  # Default LSTM + assume a uniform block of text
        data = pytesseract.image_to_data(work, output_type=pytesseract.Output.DICT, config=custom_oem_psm_config)
    except Exception:
        _logger.exception("tesseract_detector: pytesseract.image_to_data failed")
        return []

    detections: List[Dict[str, Any]] = []
    n_boxes = len(data.get("level", []))
    # fields: 'level', 'page_num', 'block_num', 'par_num', 'line_num', 'word_num',
    # 'left','top','width','height','conf','text'
    for i in range(n_boxes):
        text = str(data.get("text", [""])[i] or "").strip()
        if not text:
            continue
        try:
            conf_raw = data.get("conf", ["-1"])[i]
            # sometimes conf is string; ensure float
            conf = float(conf_raw)
        except Exception:
            conf = -1.0

        # skip low-confidence results (Tesseract uses -1 for no-confidence)
        if conf < 0:
            # keep if very likely a word but missing conf? skip for safety
            continue
        if conf < float(min_conf):
            continue

        left = int(data.get("left", [0])[i])
        top = int(data.get("top", [0])[i])
        width = int(data.get("width", [0])[i])
        height = int(data.get("height", [0])[i])

        poly = _xywh_to_polygon(left, top, width, height)
        detections.append({"box": poly, "text": text, "conf": float(conf) / 100.0})

    return detections
