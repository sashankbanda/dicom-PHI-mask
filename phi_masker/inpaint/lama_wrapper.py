# optional deep inpainting
"""
lama_wrapper.py

Simple wrapper to run LaMa-style inpainting using a PyTorch model.

This wrapper is intentionally defensive: it tries to load a TorchScript
(or regular PyTorch) model saved at `model_path`. If no usable model is
found, it can optionally fall back to OpenCV inpainting (fast but lower
quality).

USAGE
-----
from phi_masker.inpaint.lama_wrapper import LaMaInpainter
inpainter = LaMaInpainter(model_path='models/lama_model.pt', device='cuda')
out = inpainter.inpaint(image_uint8, mask_uint8)

Notes
-----
- The wrapper expects the model to accept a tensor of shape (1,3,H,W)
  and a mask tensor (1,1,H,W) and return an inpainted image tensor
  in the same shape and value range [0,1] or [0,255].
- For production you should provide a proper LaMa PyTorch checkpoint or
  a traced TorchScript model. This wrapper does not bundle the model.
"""
from __future__ import annotations

from typing import Optional
import numpy as np
import os
import logging

_logger = logging.getLogger("lama_wrapper")

try:
    import torch
    from torchvision import transforms
except Exception:
    torch = None


class LaMaInpainter:
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None, fallback: bool = True):
        """Initialize the LaMa wrapper.

        Args:
            model_path: Path to a TorchScript or PyTorch model. If None,
                        the wrapper will not attempt to load a model.
            device: 'cuda' or 'cpu'. If None, auto-detect.
            fallback: if True and model cannot be loaded, wrapper will
                      use OpenCV Telea as a fallback.
        """
        self.model_path = model_path
        self.device = device or ("cuda" if torch and torch.cuda.is_available() else "cpu")
        self.fallback = fallback

        self.model = None
        if torch is not None and model_path:
            try:
                _logger.info(f"Attempting to load LaMa model from {model_path} on {self.device}")
                # try loading as TorchScript first
                if os.path.exists(model_path):
                    try:
                        self.model = torch.jit.load(model_path, map_location=self.device)
                        self.model.eval()
                        _logger.info("Loaded TorchScript LaMa model successfully")
                    except Exception:
                        # fallback to regular load
                        self.model = torch.load(model_path, map_location=self.device)
                        if hasattr(self.model, "eval"):
                            self.model.eval()
                        _logger.info("Loaded PyTorch LaMa model checkpoint")
                else:
                    _logger.warning(f"Model path does not exist: {model_path}")
            except Exception as e:
                _logger.exception(f"Failed to load LaMa model: {e}")
                self.model = None

        if self.model is None and not self.fallback:
            raise RuntimeError("No LaMa model loaded and fallback disabled")

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Inpaint the image (uint8) inside mask (binary 0/1 or 0/255).

        Returns uint8 image same shape as input. Works for grayscale or
        3-channel images. If model is unavailable and fallback is True,
        uses OpenCV Telea inpaint.
        """
        if image is None or mask is None:
            raise ValueError("image and mask must be provided")

        # normalize inputs
        img = image.copy()
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        m = mask.copy()
        if m.dtype != np.uint8:
            m = (m > 0).astype(np.uint8) * 255

        # ensure 3-channel for LaMa
        if img.ndim == 2:
            img3 = np.stack([img, img, img], axis=-1)
        else:
            img3 = img

        H, W = img3.shape[:2]
        mask_resized = cv2_resize_mask(m, (W, H)) if m.shape[:2] != (H, W) else m

        # if model is not available, fallback
        if self.model is None:
            if self.fallback:
                _logger.warning("LaMa model not loaded — using OpenCV fallback inpaint")
                return _open_cv_inpaint(img3, mask_resized)
            else:
                raise RuntimeError("No LaMa model available and fallback disabled")

        # prepare tensors
        if torch is None:
            _logger.warning("PyTorch not available — falling back to OpenCV inpaint")
            return _open_cv_inpaint(img3, mask_resized)

        try:
            tensor = _to_tensor(img3).to(self.device)
            mask_t = _to_mask_tensor(mask_resized).to(self.device)

            with torch.no_grad():
                # the model may have different calling conventions; we try common ones
                try:
                    out = self.model(tensor, mask_t)
                except Exception:
                    # some models expect a dict or kwargs
                    out = self.model(image=tensor, mask=mask_t)

                # out expected in [0,1] or [0,255]
                if isinstance(out, tuple) or isinstance(out, list):
                    out = out[0]

                out_np = _tensor_to_image(out)

                # ensure uint8 3-channel
                out_np = np.clip(out_np, 0, 255).astype(np.uint8)

                # if input was grayscale, convert back to single channel by taking luminance
                if image.ndim == 2:
                    out_gray = cv2_rgb2gray(out_np)
                    return out_gray

                return out_np

        except Exception as e:
            _logger.exception(f"LaMa model inference failed: {e}")
            if self.fallback:
                return _open_cv_inpaint(img3, mask_resized)
            raise


# -------------------------------
# Utility helpers
# -------------------------------
import cv2


def cv2_resize_mask(mask: np.ndarray, size: tuple) -> np.ndarray:
    return cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)


def _open_cv_inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # OpenCV requires a 8-bit 1-channel mask with non-zero pixels as inpaint region
    if mask.ndim == 3:
        mask1 = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask1 = mask
    mask1 = (mask1 > 0).astype(np.uint8) * 255
    # inpaint on color image
    res = cv2.inpaint(img, mask1, 3, cv2.INPAINT_TELEA)
    return res


def _to_tensor(img: np.ndarray):
    # img: H,W,3 uint8
    import torch
    img_f = img.astype('float32') / 255.0
    # HWC -> CHW
    t = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0)
    return t


def _to_mask_tensor(mask: np.ndarray):
    import torch
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    m = (mask > 0).astype('float32')
    t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0)
    return t


def _tensor_to_image(tensor):
    import torch
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().squeeze(0)
        if arr.ndim == 3:
            # CHW -> HWC
            arr = arr.permute(1, 2, 0).numpy()
        else:
            arr = arr.numpy()
        # if values in 0..1, scale
        if arr.max() <= 1.0:
            arr = arr * 255.0
        return arr
    else:
        # assume numpy
        return np.array(tensor)


def cv2_rgb2gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
