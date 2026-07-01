"""
canvas.py
---------
Manages the virtual drawing canvas that floats over the webcam feed.
Stores strokes as lists of points so they can be replayed / exported.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional


class Canvas:
    """
    Transparent overlay canvas for drawing finger strokes.

    Attributes:
        width, height : canvas dimensions (matches camera frame).
        color         : current brush colour (BGR tuple).
        thickness     : brush stroke thickness in pixels.
    """

    def __init__(self, width: int, height: int,
                 color: Tuple[int, int, int] = (0, 0, 255),
                 thickness: int = 8):
        self.width = width
        self.height = height
        self.color = color
        self.thickness = thickness

        # The drawing surface (BGRA so we can export with alpha)
        self._surface: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)

        # Each stroke is a list of (x, y) tuples
        self._strokes: List[List[Tuple[int, int]]] = []
        self._current_stroke: List[Tuple[int, int]] = []

        self._prev_point: Optional[Tuple[int, int]] = None
        self._drawing = False

    # ------------------------------------------------------------------
    # Drawing control
    # ------------------------------------------------------------------

    def start_stroke(self, x: int, y: int):
        """Begin a new stroke at (x, y)."""
        self._drawing = True
        self._current_stroke = [(x, y)]
        self._prev_point = (x, y)

    def add_point(self, x: int, y: int):
        """Extend the active stroke to (x, y) and paint the segment."""
        if not self._drawing or self._prev_point is None:
            self.start_stroke(x, y)
            return

        cv2.line(self._surface, self._prev_point, (x, y),
                 self.color, self.thickness, lineType=cv2.LINE_AA)
        self._current_stroke.append((x, y))
        self._prev_point = (x, y)

    def end_stroke(self):
        """Finish the current stroke and archive it."""
        if self._current_stroke:
            self._strokes.append(self._current_stroke)
        self._current_stroke = []
        self._prev_point = None
        self._drawing = False

    def clear(self):
        """Wipe the canvas completely."""
        self._surface[:] = 0
        self._strokes.clear()
        self._current_stroke = []
        self._prev_point = None
        self._drawing = False

    # ------------------------------------------------------------------
    # Overlay / export
    # ------------------------------------------------------------------

    def overlay(self, frame: np.ndarray, alpha: float = 0.85) -> np.ndarray:
        """
        Blend the drawing surface on top of a camera frame.

        Args:
            frame : BGR camera frame (same resolution as canvas).
            alpha : opacity of the drawing layer.

        Returns:
            Blended BGR image.
        """
        mask = cv2.cvtColor(self._surface, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

        result = frame.copy()
        # Where strokes exist, blend drawing over frame
        fg = cv2.addWeighted(self._surface, alpha, frame, 1 - alpha, 0)
        result[mask > 0] = fg[mask > 0]
        return result

    def export_image(self) -> np.ndarray:
        """
        Return a clean white-background image of the drawing, suitable
        for OCR preprocessing.
        """
        white_bg = np.full_like(self._surface, 255)
        mask = cv2.cvtColor(self._surface, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        white_bg[mask > 0] = self._surface[mask > 0]
        return white_bg

    def is_empty(self) -> bool:
        """True if nothing has been drawn yet."""
        return not self._strokes and not self._current_stroke

    # ------------------------------------------------------------------
    # Settings helpers
    # ------------------------------------------------------------------

    def set_color(self, color: Tuple[int, int, int]):
        self.color = color

    def set_thickness(self, thickness: int):
        self.thickness = max(1, thickness)

    def save(self, path: str = "drawing.png"):
        """Save the drawing as a PNG file."""
        cv2.imwrite(path, self.export_image())
        return path
