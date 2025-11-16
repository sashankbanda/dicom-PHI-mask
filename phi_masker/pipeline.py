"""
pipeline.py

Main DICOM PHI masking pipeline.
Detects burnt-in text, matches PHI fields, builds pixel-accurate masks,
fills masked areas, and returns updated DICOM with audit + debug outputs.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple, Dict, Optional
import numpy as np
import cv2
import pydicom
from pydicom.dataset import Dataset

# local imports
from . import dicom_io
from . import preprocess
from .detectors import paddle_detector, tesseract_detector
from . import stroke_mask
from . import matcher
from . import mask_merge
from .inpaint import fill_inpaint
from .tools import audit_logger
from .tools import debug_viz


def process_dicom(path: str) -> Tuple[Optional[Dataset], Dict]:
    meta = {"file": path}

    # debug output folder
    debug_dir = Path("debug") / Path(path).stem
    debug_dir.mkdir(parents=True, exist_ok=True)
    meta["debug_dir"] = str(debug_dir)

    ds = dicom_io.load_dicom(path)
    if ds is None:
        meta["message"] = "Failed to load DICOM"
        return None, meta

    # extract working image
    pixel_arr, cfg = dicom_io.extract_pixels(ds)
    original_uint8 = preprocess.prepare_working_image(pixel_arr)

    # -------------------------------------------------
    # 1. multi-detector OCR
    # -------------------------------------------------
    detections = []

    # PaddleOCR
    try:
        dp = paddle_detector.detect(original_uint8)
        detections.extend(dp)
    except Exception:
        pass

    # Tesseract fallback
    try:
        dt = tesseract_detector.detect(original_uint8)
        detections.extend(dt)
    except Exception:
        pass

    if len(detections) == 0:
        meta["message"] = "No text detected"
        return ds, meta

    # DEBUG
    try:
        debug_viz.save_boxes(original_uint8, detections, debug_dir / "ocr_boxes.jpg")
    except Exception:
        pass

    # -------------------------------------------------
    # 2. Stroke masks for each detected word
    # -------------------------------------------------
    stroke_masks = []
    for det in detections:
        m = stroke_mask.build_mask(original_uint8, det)
        if m is not None:
            stroke_masks.append({
                "mask": m,
                "box": det["box"],
                "text": det.get("text", "")
            })

    if not stroke_masks:
        meta["message"] = "No stroke masks produced"
        return ds, meta

    # DEBUG: combined stroke mask
    try:
        combined = np.zeros_like(original_uint8)
        for sm in stroke_masks:
            combined = np.maximum(combined, sm["mask"])
        debug_viz.save_mask(combined, debug_dir / "stroke_masks.png")
    except Exception:
        pass

    # -------------------------------------------------
    # 3. Matcher: find PHI label+value regions
    # -------------------------------------------------
    phi_regions = matcher.find_phi_regions(stroke_masks)

    if not phi_regions:
        meta["message"] = "No PHI found"
        return ds, meta

    # DEBUG: region drawing
    try:
        debug_viz.save_regions(original_uint8, phi_regions, debug_dir / "phi_regions.png")
    except Exception:
        pass

    # -------------------------------------------------
    # 4. Merge region masks
    # -------------------------------------------------
    final_mask, debug_overlay = mask_merge.merge_regions(
        original_uint8,
        phi_regions,
        return_debug=True
    )

    # DEBUG: final mask + overlay
    try:
        debug_viz.save_mask(final_mask, debug_dir / "final_mask.png")
        if debug_overlay is not None:
            cv2.imwrite(str(debug_dir / "final_mask_overlay.jpg"), debug_overlay)
    except Exception:
        pass

    # -------------------------------------------------
    # 5. Fill masked areas (conservative fill)
    # -------------------------------------------------
    masked_img = fill_inpaint.apply_fill(original_uint8, final_mask)

    # DEBUG: masked output
    try:
        cv2.imwrite(str(debug_dir / "final_masked_preview.jpg"), masked_img)
    except Exception:
        pass

    # -------------------------------------------------
    # 6. Convert back to DICOM scale
    # -------------------------------------------------
    final_pixels = dicom_io.restore_pixels(masked_img, cfg)
    ds.PixelData = final_pixels.tobytes()

    # preview for run.py
    meta["preview_bytes"] = _make_jpg_preview(masked_img)

    # -------------------------------------------------
    # 7. Audit logging
    # -------------------------------------------------
    audit_logger.log(meta, phi_regions)

    return ds, meta


def _make_jpg_preview(img: np.ndarray) -> Optional[bytes]:
    try:
        ok, buf = cv2.imencode(".jpg", img)
        if ok:
            return buf.tobytes()
        return None
    except Exception:
        return None
