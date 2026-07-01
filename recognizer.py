"""
recognizer.py
-------------
Converts a canvas drawing image into text using EasyOCR.
Applies preprocessing steps to maximise recognition accuracy.
"""

import cv2
import numpy as np
from typing import Optional


class Recognizer:
    """
    Wraps EasyOCR for handwriting-to-text conversion.
    The reader is loaded once and reused to avoid repeated initialisation cost.
    """

    def __init__(self, languages: list = None):
        """
        Args:
            languages: List of language codes for EasyOCR (default: English).
        """
        if languages is None:
            languages = ['en']
        print("[Recognizer] Loading OCR engine – this may take a moment …")
        import easyocr
        self._reader = easyocr.Reader(languages, gpu=False, verbose=False)
        print("[Recognizer] OCR engine ready.")

    # ------------------------------------------------------------------

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Clean up the canvas image to improve OCR accuracy.

        Steps:
          1. Convert to grayscale.
          2. Invert (dark strokes on white → white strokes on dark is worse for OCR,
             so we keep white background / dark strokes).
          3. Gaussian blur to reduce noise.
          4. Adaptive threshold to binarise.
          5. Dilate slightly to thicken thin strokes.
          6. Pad the image so text is not touching edges.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Gaussian denoise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        # Binarise – white background, dark ink
        _, binary = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY_INV)

        # Dilate strokes slightly
        kernel = np.ones((2, 2), np.uint8)
        dilated = cv2.dilate(binary, kernel, iterations=1)

        # Add white padding around the content
        padded = cv2.copyMakeBorder(dilated, 20, 20, 20, 20,
                                     cv2.BORDER_CONSTANT, value=0)

        # Invert back to dark-on-white for EasyOCR
        result = cv2.bitwise_not(padded)
        return result

    def recognize(self, canvas_image: np.ndarray) -> str:
        """
        Run OCR on the given canvas image.

        Args:
            canvas_image: BGR image exported from Canvas.export_image().

        Returns:
            Recognised text string, or empty string if nothing found.
        """
        processed = self.preprocess(canvas_image)

        # EasyOCR accepts numpy arrays directly
        results = self._reader.readtext(
            processed,
            detail=1,
            paragraph=False,
            width_ths=0.9,
            text_threshold=0.3,
            low_text=0.3,
        )

        if not results:
            return ""

        # Sort results top-to-bottom, left-to-right
        results.sort(key=lambda r: (r[0][0][1], r[0][0][0]))

        words = []
        for (_, text, confidence) in results:
            if confidence > 0.1:       # Accept even low-confidence results
                words.append(text)

        return " ".join(words)
