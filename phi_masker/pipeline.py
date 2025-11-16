# phi_masker/pipeline.py
"""
High-level PHI masking pipeline.

process_dicom(path, *, preview=True, use_paddle=True, use_tesseract=True)

Steps:
 1. Load DICOM (dicom_io.load_dicom)
 2. Extract float32 image + cfg (dicom_io.extract_pixels)
 3. Prepare uint8 working image for OCR (preprocess.prepare_working_image)
 4. Run detectors and fuse results (detectors.detect_all)
 5. Build pixel-accurate stroke masks for each detection (stroke_mask.build_mask)
 6. Find PHI regions via matcher.find_phi_regions
 7. Merge region masks into final mask (mask_merge.merge_regions)
 8. Fill masked pixels using local median (inpaint.fill_inpaint.apply_fill)
 9. Restore pixels to original dtype (dicom_io.restore_pixels)
10. Update ds.PixelData (dicom_io.set_pixeldata)
11. Create JPG preview bytes and audit log entry

Returns:
    (dataset_or_none, meta_dict)
"""
from __future__ import annotations

from typing import Tuple, Dict, Optional, List
import io
import logging

import numpy as np
import pydicom

from . import dicom_io
from . import preprocess
from .detectors import detect_all
from . import stroke_mask
from . import matcher
from . import mask_merge
from .inpaint import fill_inpaint
from .tools import audit_logger

_logger = logging.getLogger("pipeline")


def _make_jpg_preview_bytes(img: np.ndarray) -> Optional[bytes]:
    """Encode uint8 image to JPEG bytes for preview (grayscale or color)."""
    try:
        import cv2
        if img is None:
            return None
        # if grayscale, cv2.imencode accepts single-channel
        ok, buf = cv2.imencode(".jpg", img)
        if ok:
            return buf.tobytes()
    except Exception:
        _logger.debug("Failed to create preview JPEG", exc_info=True)
    return None


def process_dicom(path: str, *, preview: bool = True, use_paddle: bool = True, use_tesseract: bool = True) -> Tuple[Optional[pydicom.dataset.Dataset], Dict]:
    """
    Process a single DICOM file and remove burnt-in PHI.

    Returns:
        (dataset_or_none, meta)
    """
    meta: Dict = {"file": path, "message": None}
    ds = dicom_io.load_dicom(path)
    if ds is None:
        meta["message"] = "Failed to load DICOM"
        return None, meta

    try:
        float_img, cfg = dicom_io.extract_pixels(ds)
    except Exception as e:
        _logger.exception("Failed to extract pixels")
        meta["message"] = f"Pixel extraction failed: {e}"
        return None, meta

    try:
        working = preprocess.prepare_working_image(float_img, cfg, enhance=True)
    except Exception as e:
        _logger.exception("Failed to prepare working image")
        meta["message"] = f"Preprocess failed: {e}"
        return None, meta

    # Run detectors (fused)
    try:
        detections = detect_all(working, use_paddle=use_paddle, use_tesseract=use_tesseract)
    except Exception as e:
        _logger.exception("Detection step failed")
        detections = []

    if not detections:
        # nothing to redact
        meta["message"] = "No text detected"
        # still create preview if requested
        if preview:
            meta["preview_bytes"] = _make_jpg_preview_bytes(working)
        return ds, meta

    # Build stroke masks per detection
    stroke_masks: List[Dict] = []
    for det in detections:
        try:
            mask = stroke_mask.build_mask(working, det)
            if mask is None:
                continue
            stroke_masks.append({"mask": mask, "box": det.get("box"), "text": det.get("text", "")})
        except Exception:
            _logger.exception("Failed to build stroke mask for detection; skipping")

    if not stroke_masks:
        meta["message"] = "No stroke masks generated"
        if preview:
            meta["preview_bytes"] = _make_jpg_preview_bytes(working)
        return ds, meta

    # Find PHI regions (label + value grouping)
    try:
        phi_regions = matcher.find_phi_regions(stroke_masks)
    except Exception as e:
        _logger.exception("Matcher failed")
        meta["message"] = f"Matcher error: {e}"
        if preview:
            meta["preview_bytes"] = _make_jpg_preview_bytes(working)
        return ds, meta

    if not phi_regions:
        meta["message"] = "No PHI found"
        if preview:
            meta["preview_bytes"] = _make_jpg_preview_bytes(working)
        return ds, meta

    # Merge masks
    try:
        final_mask = mask_merge.merge_regions(working, phi_regions)
    except Exception as e:
        _logger.exception("Mask merging failed")
        meta["message"] = f"Mask merge failed: {e}"
        if preview:
            meta["preview_bytes"] = _make_jpg_preview_bytes(working)
        return ds, meta

    if final_mask is None or final_mask.sum() == 0:
        meta["message"] = "No mask generated"
        if preview:
            meta["preview_bytes"] = _make_jpg_preview_bytes(working)
        return ds, meta

    # Apply conservative inpainting / fill
    try:
        filled = fill_inpaint.apply_fill(working, final_mask, border=4)
    except Exception as e:
        _logger.exception("Inpaint/fill failed")
        meta["message"] = f"Inpaint failed: {e}"
        if preview:
            meta["preview_bytes"] = _make_jpg_preview_bytes(working)
        return ds, meta

    # Restore to original dtype and write back to dataset
    try:
        final_pixels = dicom_io.restore_pixels(filled, cfg)
    except Exception as e:
        _logger.exception("Restore pixels failed")
        meta["message"] = f"Restore failed: {e}"
        if preview:
            meta["preview_bytes"] = _make_jpg_preview_bytes(filled)
        return ds, meta

    try:
        # If shapes mismatch, attempt to handle common single-frame case
        # Many DICOMs expect pixel array shaped like cfg['shape'].
        # dicom_io.set_pixeldata performs minimal checks.
        dicom_io.set_pixeldata(ds, final_pixels)
    except Exception as e:
        _logger.exception("Failed to set PixelData on dataset")
        meta["message"] = f"Failed to update PixelData: {e}"
        if preview:
            meta["preview_bytes"] = _make_jpg_preview_bytes(filled)
        return None, meta

    # Make preview
    if preview:
        meta["preview_bytes"] = _make_jpg_preview_bytes(filled)

    meta["message"] = "Success"

    # Audit log (safe values)
    try:
        audit_logger.log(meta, phi_regions)
    except Exception:
        _logger.exception("Audit logging failed")

    return ds, meta
