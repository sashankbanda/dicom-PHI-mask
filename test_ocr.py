from paddleocr import PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang='en')  # 2.6.1.3 supports this
print("Loaded")
