# phi_masker/preprocess.py
"""
Preprocessing helpers for OCR / detection.

Design goals:
- Provide a deterministic mapping from the float32 intensity domain (as
  returned by dicom_io.extract_pixels) -> uint8 "working image" that is
  good for text detection and OCR.
- Avoid destructive transforms that would prevent restoring pixels later.
  The mapping is linear between cfg["min_val"]..cfg["max_val"] -> 0..255.
- Expose additional helpers (CLAHE, denoise, gamma) used selectively.
- Provide a single entry `prepare_working_image(arr, cfg, ...)` which
  produces a uint8 grayscale image suitable for detectors.

Usage:
    float_img, cfg = dicom_io.extract_pixels(ds)
    working = prepare_working_image(float_img, cfg, enhance=True)
"""
from __future__ import annotations

from typing import Tuple, Optional
import numpy as np
import cv2
import logging

_logger = logging.getLogger("preprocess")


def _linear_map_to_uint8(arr: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """Linearly map float32 arr in [min_val, max_val] -> uint8 [0,255]."""
    if max_val <= min_val:
        # defensive
        _logger.debug("Degenerate min/max in linear mapping; using arr min/max")
        min_val = float(np.nanmin(arr))
        max_val = float(np.nanmax(arr))
        if max_val <= min_val:
            max_val = min_val + 1.0

    scaled = (arr.astype(np.float32) - min_val) / (max_val - min_val)
    scaled = np.clip(scaled, 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE to a grayscale uint8 image."""
    if img is None:
        raise ValueError("img required")
    if img.ndim != 2:
        raise ValueError("CLAHE expects a single-channel image")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img)


def denoise_bilateral(img: np.ndarray, d: int = 7, sigma_color: int = 75, sigma_space: int = 75) -> np.ndarray:
    """Light denoising that keeps edges (useful prior to gradient-based stroke extraction)."""
    if img is None:
        raise ValueError("img required")
    if img.ndim != 2:
        raise ValueError("expects grayscale img")
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def gamma_correct(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Apply gamma correction on a uint8 image. gamma <1 brightens, >1 darkens."""
    if img is None:
        raise ValueError("img required")
    inv = 1.0 / float(gamma) if gamma != 0 else 1.0
    table = np.array([(i / 255.0) ** inv * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, table)


def enhance_for_ocr(img: np.ndarray, use_clahe: bool = True, denoise: bool = True, gamma: Optional[float] = None) -> np.ndarray:
    """
    Convenience pipeline to prepare an OCR-friendly uint8 grayscale image.

    Steps (applied in order):
    - optional bilateral denoise
    - optional CLAHE
    - optional gamma correction

    Keep changes moderate — aggressive transforms can break stroke extraction.
    """
    out = img.copy()
    if denoise:
        out = denoise_bilateral(out)
    if use_clahe:
        try:
            out = apply_clahe(out)
        except Exception:
            # fall back gracefully
            _logger.debug("CLAHE failed, skipping")
    if gamma is not None and gamma != 1.0:
        try:
            out = gamma_correct(out, gamma)
        except Exception:
            _logger.debug("Gamma correction failed or invalid value, skipping")
    return out


def prepare_working_image(arr: np.ndarray, cfg: Optional[dict] = None, *,
                          enhance: bool = True,
                          use_clahe: bool = True,
                          denoise: bool = True,
                          gamma: Optional[float] = None) -> np.ndarray:
    """
    Convert the float32 intensity array (from dicom_io.extract_pixels) into
    a uint8 grayscale image suitable for text detection and OCR.

    Args:
        arr: float32 intensity image (slope/intercept already applied).
        cfg: optional dict returned by extract_pixels. If provided, uses
             cfg['min_val'], cfg['max_val'] for deterministic mapping.
             If not provided, min/max are computed from arr.
        enhance: whether to run optional enhancement (CLAHE, denoise, gamma)
        use_clahe / denoise / gamma: controls for enhancement

    Returns:
        uint8 grayscale image (H x W)
    """
    if arr is None:
        raise ValueError("arr required")

    if cfg is None:
        min_val = float(np.nanmin(arr))
        max_val = float(np.nanmax(arr))
    else:
        min_val = float(cfg.get("min_val", float(np.nanmin(arr))))
        max_val = float(cfg.get("max_val", float(np.nanmax(arr))))

    working = _linear_map_to_uint8(arr, min_val, max_val)

    # For extremely low-contrast images, apply a tiny percentile stretch
    # but keep it conservative to allow restoration later.
    if working.std() < 6:  # empirically small variance
        lo = np.percentile(working, 1)
        hi = np.percentile(working, 99)
        if hi > lo:
            working = np.clip((working - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)

    if enhance:
        working = enhance_for_ocr(working, use_clahe=use_clahe, denoise=denoise, gamma=gamma)

    return working
