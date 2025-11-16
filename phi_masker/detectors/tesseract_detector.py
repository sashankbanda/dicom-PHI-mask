"""
tesseract_detector.py

Fallback detector using Tesseract OCR.
This is weaker than PaddleOCR but helps in cases where Paddle misses
strange fonts or very faint text.

Returns detections in the same format as paddle_detector:
    {
        'box': [(x1,y1), (x2,y2), (x3,y3), (x4,y4)],
        'text': str,
        'conf': float
    }
"""
from __future__ import annotations

import pytesseract
import numpy as np
import cv2
from typing import List, Dict, Any
import logging

_logger = logging.getLogger("tesseract_detector")


def detect(img: np.ndarray) -> List[Dict[str, Any]]:
    if img is None:
        return []

    # ensure grayscale
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # ask tesseract for word-level boxes
    try:
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
    except Exception as e:
        _logger.warning(f"Tesseract failed: {e}")
        return []

    detections = []
    n = len(data.get("text", []))
    for i in range(n):
        txt = data["text"][i]
        if not txt or txt.strip() == "":
            continue

        try:
            conf = float(data.get("conf", ["0"])[i])
            if conf < 0:
                conf = 0.0
            if conf > 1.0:
                conf = conf / 100.0
        except Exception:
            conf = 0.0

        x, y, w, h = (
            data.get("left")[i],
            data.get("top")[i],
            data.get("width")[i],
            data.get("height")[i],
        )

        box = [
            (x, y),
            (x + w, y),
            (x + w, y + h),
            (x, y + h),
        ]

        detections.append({"box": box, "text": txt, "conf": conf})

    return detections
