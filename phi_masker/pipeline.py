"""
pipeline.py

High-level orchestration for PHI masking.
This file defines `process_dicom(path)` which is called by run.py.

For now, this is a skeleton. We'll fill modules incrementally.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple, Dict, Optional
import numpy as np
import pydicom
from pydicom.dataset import Dataset

# local imports (modules will be implemented next)
from . import dicom_io
from . import preprocess
from .detectors import paddle_detector, tesseract_detector
from . import stroke_mask
from . import matcher
from . import mask_merge
from .inpaint import fill_inpaint
from .tools import audit_logger


def process_dicom(path: str) -> Tuple[Optional[Dataset], Dict]:
    """
    Main pipeline entry.
    Loads DICOM, detects burnt-in PHI text, masks PHI regions, inpaints,
    and returns modified dataset + metadata.
    
    Returns (None, meta) if file should be skipped or moved to review.
    """
    meta = {"file": path}
    ds = dicom_io.load_dicom(path)
    if ds is None:
        meta["message"] = "Failed to load DICOM"
        return None, meta

    # Step 1: get pixel array
    pixel_arr, cfg = dicom_io.extract_pixels(ds)
    original_uint8 = preprocess.prepare_working_image(pixel_arr)

    # Step 2: multi-detector text detection
    detections = []
    # paddle detector
    try:
        det_paddle = paddle_detector.detect(original_uint8)
        detections.extend(det_paddle)
    except Exception:
        pass
    # tesseract fallback
    try:
        det_tess = tesseract_detector.detect(original_uint8)
        detections.extend(det_tess)
    except Exception:
        pass

    if not detections:
        meta["message"] = "No text detected"
        return ds, meta

    # Step 3: refine each box into pixel-level stroke mask
    stroke_masks = []
    for det in detections:
        mask = stroke_mask.build_mask(original_uint8, det)
        if mask is not None:
            stroke_masks.append({"mask": mask, "box": det["box"], "text": det.get("text", "")})

    if not stroke_masks:
        meta["message"] = "No stroke masks generated"
        return ds, meta

    # Step 4: OCR text + classify PHI
    # matcher groups label+value pairs and returns regions to mask
    phi_regions = matcher.find_phi_regions(stroke_masks)
    if not phi_regions:
        meta["message"] = "No PHI found"
        return ds, meta

    # Step 5: merge masks into final binary mask
    final_mask = mask_merge.merge_regions(original_uint8, phi_regions)

    # Step 6: conservative fill inside mask (local median fill)
    masked_img = fill_inpaint.apply_fill(original_uint8, final_mask)

    # Step 7: convert back to original scale/dtype
    final_pixels = dicom_io.restore_pixels(masked_img, cfg)

    # Step 8: update dataset
    ds.PixelData = final_pixels.tobytes()

    # Step 9: make JPG preview
    meta["preview_bytes"] = _make_jpg_preview(masked_img)

    # logging
    audit_logger.log(meta, phi_regions)

    return ds, meta


def _make_jpg_preview(img: np.ndarray) -> Optional[bytes]:
    try:
        import cv2
        ret, buf = cv2.imencode(".jpg", img)
        if ret:
            return buf.tobytes()
        return None
    except Exception:
        return None
