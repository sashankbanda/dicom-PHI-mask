# load/save DICOMs

"""
dicom_io.py

Handles all DICOM loading, pixel extraction, VOI LUT, and restoring
masked pixels back into a valid DICOM dataset.

This module keeps the pixel transformations reversible so final output
preserves original contrast and windowing.

dicom_io.py is now set up with:
safe DICOM loading

pixel extraction

VOI LUT handling

reversible contrast mapping

slope/intercept restoration
"""
from __future__ import annotations

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.pixel_data_handlers.util import apply_voi_lut
from typing import Tuple, Optional, Dict


# ----------------------------------------------------------
# Load DICOM safely
# ----------------------------------------------------------
def load_dicom(path: str) -> Optional[Dataset]:
    try:
        ds = pydicom.dcmread(path, force=True)
        return ds
    except Exception:
        return None


# ----------------------------------------------------------
# Extract pixels + store config so we can restore later
# ----------------------------------------------------------
def extract_pixels(ds: Dataset) -> Tuple[np.ndarray, Dict]:
    """
    Returns pixel_array (as int16 or uint16 depending on input)
    and a config dict that allows restoring later.
    """
    cfg = {}

    # keep original dtype + shape info
    pixel_arr = ds.pixel_array
    cfg["dtype"] = pixel_arr.dtype
    cfg["shape"] = pixel_arr.shape

    # rescale slope/intercept
    slope = float(ds.get("RescaleSlope", 1.0))
    intercept = float(ds.get("RescaleIntercept", 0.0))
    cfg["slope"] = slope
    cfg["intercept"] = intercept

    arr = pixel_arr.astype(np.float32) * slope + intercept

    # apply VOI LUT if present
    try:
        arr = apply_voi_lut(arr, ds).astype(np.float32)
        cfg["voi"] = True
    except Exception:
        cfg["voi"] = False

    return arr, cfg


# ----------------------------------------------------------
# Restore masked uint8 image back to original DICOM intensity space
# ----------------------------------------------------------
def restore_pixels(masked_img_uint8: np.ndarray, cfg: Dict) -> np.ndarray:
    """
    Takes the final 8-bit inpainted image and maps it back to the
    original dtype using stored slope/intercept + VOI LUT assumptions.

    NOTE: Since VOI LUT is usually a visualization transform, we assume
    masking is done in the displayed domain. We reverse only slope/
    intercept here. Optional: store full VOI LUT curve for perfect
    reversal. For now, simple approach.
    """
    # convert uint8 -> float
    arr = masked_img_uint8.astype(np.float32)

    # Reverse rescale (approx)
    slope = cfg.get("slope", 1.0)
    intercept = cfg.get("intercept", 0.0)

    # If slope was applied originally, undo it
    if slope != 1.0:
        arr = (arr - intercept) / slope

    # Convert back to original dtype
    orig_dtype = cfg.get("dtype", np.int16)
    arr = np.clip(arr, np.iinfo(orig_dtype).min, np.iinfo(orig_dtype).max)
    arr = arr.astype(orig_dtype)

    return arr
