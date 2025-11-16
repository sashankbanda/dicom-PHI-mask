# phi_masker/detectors/__init__.py
"""
Detectors package.

Provides:
- paddle_detector.detect(img)
- tesseract_detector.detect(img)
- detect_all(img, use_paddle=True, use_tesseract=True)  # fused results
"""
from . import paddle_detector, tesseract_detector, utils

def detect_all(img, use_paddle=True, use_tesseract=True):
    """Run available detectors and fuse their outputs.

    Returns a list of detections in the format:
      {"box": [(x,y),...], "text": str, "conf": float}
    """
    dets = []

    if use_paddle:
        try:
            dets.extend(paddle_detector.detect(img))
        except Exception:
            # leave logging to submodule
            pass

    if use_tesseract:
        try:
            dets.extend(tesseract_detector.detect(img))
        except Exception:
            pass

    if not dets:
        return []

    # fuse overlapping boxes / duplicates
    fused = utils.merge_detections(dets, iou_thresh=0.45)
    return fused
