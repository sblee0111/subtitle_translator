# -*- coding: utf-8 -*-
r"""설치 확인: .venv\Scripts\python.exe test_setup.py"""

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

import cv2
print(f"OpenCV: {cv2.__version__}")

import mss
print("mss: OK")

from deep_translator import GoogleTranslator
result = GoogleTranslator(source="en", target="ko").translate("Hello, world!")
print(f"번역 테스트: Hello, world! -> {result}")

import easyocr
print("EasyOCR: OK (첫 실행 시 OCR 모델을 자동 다운로드합니다)")

print("\n모든 구성 요소 정상!")
