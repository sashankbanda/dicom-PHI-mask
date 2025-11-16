# phi_masker/dicom_io.py
"""
Safe DICOM I/O helpers.

Design goals:
- Load DICOMs reliably.
- Extract a reproducible float32 image representation for processing
  (rescale slope/intercept applied, but no VOI LUT).
- Record minimal metadata required to map a uint8 "working image"
  back to the original DICOM pixel value space.
- Restore an inpainted uint8 image back to the original dtype with
  conservative clipping.

Notes:
- We intentionally do NOT try to invert VOI LUTs. VOI LUTs are visualization
  transforms and often non-linear; in most pipelines it's safer to operate
  on a rescaled pixel array (slope/intercept applied) and use linear mapping
  between uint8 working image <-> original data domain.
- This function supports single-frame and simple multi-frame datasets,
  but it does not attempt to rewrite complex per-frame functional groups.
"""
from __future__ import annotations

from typing import Tuple, Dict, Optional
from pathlib import Path
import numpy as np
import pydicom
from pydicom.dataset import Dataset
import logging

_logger = logging.getLogger("dicom_io")


def load_dicom(path: str) -> Optional[Dataset]:
    """Load a DICOM Dataset. Returns None on failure."""
    try:
        ds = pydicom.dcmread(path, force=True)
        return ds
    except Exception as e:
        _logger.exception("Failed to read DICOM: %s", e)
        return None


def extract_pixels(ds: Dataset) -> Tuple[np.ndarray, Dict]:
    """
    Extract a float32 image suitable for downstream processing.

    Returns:
        arr: np.ndarray (float32). This is the raw pixel array with
             RescaleSlope/RescaleIntercept applied: pixel * slope + intercept.
             No VOI LUT is applied here.
        cfg: dict with enough info to reverse-map a uint8 working image
             back to original pixel dtype. Keys:
                - dtype: original numpy dtype (e.g. np.int16)
                - shape: original pixel_array shape
                - slope: RescaleSlope (float)
                - intercept: RescaleIntercept (float)
                - min_val, max_val: min/max of the rescaled float image
                - bits_allocated: ds.BitsAllocated (int) if present
                - pixel_representation: ds.PixelRepresentation (0 unsigned,1 signed)
                - samples_per_pixel: ds.SamplesPerPixel (int)
                - photometric: ds.PhotometricInterpretation (str) if present
                - frames: number of frames (1 if single-frame)
    """
    cfg: Dict = {}
    try:
        # Access pixel array (may raise if unsupported transfer syntax)
        pixel_arr = ds.pixel_array  # numpy array
    except Exception as e:
        _logger.exception("Failed to access pixel_array: %s", e)
        raise

    # Store original dtype and shape
    cfg["dtype"] = pixel_arr.dtype
    cfg["shape"] = pixel_arr.shape

    # Collect basic DICOM pixel metadata if available
    cfg["bits_allocated"] = int(getattr(ds, "BitsAllocated", 8))
    cfg["pixel_representation"] = int(getattr(ds, "PixelRepresentation", 0))
    cfg["samples_per_pixel"] = int(getattr(ds, "SamplesPerPixel", 1))
    cfg["photometric"] = getattr(ds, "PhotometricInterpretation", None)
    cfg["frames"] = int(getattr(ds, "NumberOfFrames", 1))

    # Rescale slope/intercept
    slope = float(ds.get("RescaleSlope", 1.0))
    intercept = float(ds.get("RescaleIntercept", 0.0))
    cfg["slope"] = slope
    cfg["intercept"] = intercept

    # Apply slope/intercept to get physical/intensity domain (float32)
    arr = pixel_arr.astype(np.float32) * slope + intercept

    # Record min/max for deterministic linear mapping to uint8
    cfg["min_val"] = float(np.nanmin(arr))
    cfg["max_val"] = float(np.nanmax(arr))
    # protect against degenerate ranges
    if cfg["max_val"] <= cfg["min_val"]:
        # Expand a tiny range so mapping doesn't divide by zero
        cfg["max_val"] = cfg["min_val"] + 1.0

    return arr.astype(np.float32), cfg


def restore_pixels(masked_img_uint8: np.ndarray, cfg: Dict) -> np.ndarray:
    """
    Map a uint8 inpainted/filled image back to the original DICOM pixel dtype.

    Arguments:
        masked_img_uint8: np.ndarray (H x W) or (H x W x 3) with dtype uint8.
                          This is the final working image after inpainting.
        cfg: dict returned by extract_pixels().

    Returns:
        final_pixels: np.ndarray in original dtype and original value range,
                      suitable to set as ds.PixelData (but caller should
                      ensure any necessary DICOM attributes are consistent).
    """
    if masked_img_uint8 is None or cfg is None:
        raise ValueError("masked_img_uint8 and cfg are required")

    # Ensure uint8 input
    if masked_img_uint8.dtype != np.uint8:
        _logger.debug("Converting masked image to uint8 before restore")
        masked = np.clip(masked_img_uint8, 0, 255).astype(np.uint8)
    else:
        masked = masked_img_uint8

    # If input is color but original was single-channel, convert back to single channel
    samples = int(cfg.get("samples_per_pixel", 1))
    if samples == 1 and masked.ndim == 3:
        # convert RGB -> gray via luminance approximation
        if masked.shape[2] >= 3:
            r = masked[..., 0].astype(np.float32)
            g = masked[..., 1].astype(np.float32)
            b = masked[..., 2].astype(np.float32)
            gray = (0.299 * r + 0.587 * g + 0.114 * b)
            masked_gray = np.clip(gray, 0, 255).astype(np.uint8)
            masked = masked_gray
        else:
            # Unexpected channel count; collapse by taking first channel
            masked = masked[..., 0]

    # Now map uint8 -> float in the rescaled intensity domain
    min_val = float(cfg.get("min_val", 0.0))
    max_val = float(cfg.get("max_val", 255.0))

    # linear map [0,255] -> [min_val, max_val]
    float_back = (masked.astype(np.float32) / 255.0) * (max_val - min_val) + min_val

    # Undo rescale slope/intercept to get back raw stored pixel values
    slope = float(cfg.get("slope", 1.0))
    intercept = float(cfg.get("intercept", 0.0))

    if slope == 0:
        slope = 1.0  # defensive
    # raw_pixel = (visual_value - intercept) / slope
    raw_pixels = (float_back - intercept) / slope

    # Cast back to original dtype with clipping
    orig_dtype = cfg.get("dtype", np.int16)
    # Determine allowed numeric range
    try:
        dtype_info = np.iinfo(orig_dtype)
        lo, hi = int(dtype_info.min), int(dtype_info.max)
    except Exception:
        # fallback for float or unknown types
        lo, hi = -32768, 32767

    raw_clipped = np.clip(np.rint(raw_pixels), lo, hi).astype(orig_dtype)

    # If original was multi-frame with shape (N, H, W) or similar, try to preserve shape
    orig_shape = cfg.get("shape")
    if orig_shape is not None:
        # if shapes mismatch but total pixel count matches, attempt reshape
        if raw_clipped.shape != tuple(orig_shape):
            try:
                raw_clipped = raw_clipped.reshape(orig_shape)
            except Exception:
                # if reshape not possible, leave as-is; caller must handle frames
                _logger.debug("Could not reshape restored pixels to original shape")

    return raw_clipped


# helper to write PixelData back to dataset (caller may choose to use this)
def set_pixeldata(ds: Dataset, final_pixels: np.ndarray) -> None:
    """
    Utility to set ds.PixelData from final_pixels. This writes the raw bytes
    but does not attempt to update complex functional group metadata.

    Use carefully: for most single-frame grayscale datasets this is sufficient.
    """
    if final_pixels is None:
        raise ValueError("final_pixels required")

    # Ensure correct byte ordering
    if final_pixels.dtype.byteorder == ">":
        final_pixels = final_pixels.byteswap().newbyteorder()

    ds.PixelData = final_pixels.tobytes()

    # Update some basic attributes to keep things consistent
    # BitsAllocated and SamplesPerPixel should already match original dataset.
    # If they don't, consider updating them explicitly here.
    return
