from phi_masker import pipeline
from phi_masker import dicom_io, preprocess, paddle_detector, stroke_mask, matcher
import sys

p = "input_dicoms/example.dcm"   # change to a real file
ds = dicom_io.load_dicom(p)
arr, cfg = dicom_io.extract_pixels(ds)
img = preprocess.prepare_working_image(arr)

# run OCR (paddle + tesseract)
dets = paddle_detector.detect(img)
print("Paddle detections:", len(dets))
# optional: append tesseract fallback
# from phi_masker.detectors import tesseract_detector
# dets += tesseract_detector.detect(img)

# build stroke masks
sms = []
for det in dets:
    m = stroke_mask.build_mask(img, det)
    if m is not None:
        sms.append({"mask": m, "box": det["box"], "text": det.get("text","")})

regions = matcher.find_phi_regions(sms)
print("PHI regions found:", len(regions))
for r in regions:
    print(" LABEL:", r["label"])
    print(" WORDS:", [w["text"] for w in r["words"]])
