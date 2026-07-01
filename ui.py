"""
ui.py
-----
Renders the on-screen HUD: status bar, gesture hint, brush settings,
and the live recognised-text overlay directly on the canvas frame.
"""

import cv2
import numpy as np
from utils import put_text_with_bg, put_multiline_text


# Colour palette (BGR)
COLOR_GREEN  = (0, 220, 80)
COLOR_RED    = (0, 60, 220)
COLOR_YELLOW = (0, 200, 220)
COLOR_WHITE  = (240, 240, 240)
COLOR_BLACK  = (10, 10, 10)
COLOR_CYAN   = (200, 200, 0)
COLOR_ORANGE = (0, 140, 255)


GESTURE_HINTS = {
    'draw'      : 'Index finger UP  ->  Drawing',
    'pause'     : 'Two fingers UP  ->  Paused  (text appears now)',
    'erase'     : 'Three fingers UP  ->  Erasing',
    'clear'     : 'Open palm  ->  Canvas cleared!',
    'recognize' : 'Pinch  ->  Recognising...',
    'unknown'   : 'Waiting for hand...',
}

STATUS_COLORS = {
    'Drawing'    : COLOR_GREEN,
    'Paused'     : COLOR_YELLOW,
    'Recognising': COLOR_ORANGE,
    'Cleared'    : COLOR_RED,
    'Ready'      : COLOR_CYAN,
}


class UI:
    """Draws HUD elements onto the live frame."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self._status_msg: str = 'Ready'

    def set_status(self, msg: str):
        self._status_msg = msg

    # ------------------------------------------------------------------

    def render(
        self,
        frame: np.ndarray,
        gesture: str,
        recognized_text: str,
        brush_color,
        brush_thickness: int,
    ) -> np.ndarray:
        """
        Composite all HUD elements onto frame (in-place).

        Args:
            frame           : The blended camera + canvas frame.
            gesture         : Current confirmed gesture string.
            recognized_text : Latest OCR result (shown live on canvas).
            brush_color     : Current brush BGR colour tuple.
            brush_thickness : Current brush size.

        Returns:
            The annotated frame.
        """
        h, w = frame.shape[:2]

        # ── Top status bar ───────────────────────────────────────────
        status_color = STATUS_COLORS.get(self._status_msg, COLOR_WHITE)
        put_text_with_bg(
            frame,
            f"  {self._status_msg}  ",
            (10, 32),
            font_scale=0.75,
            thickness=2,
            text_color=status_color,
            bg_color=(20, 20, 20),
            padding=6,
        )

        # ── Gesture hint (bottom-left) ────────────────────────────────
        hint = GESTURE_HINTS.get(gesture, '')
        put_text_with_bg(
            frame,
            hint,
            (10, h - 16),
            font_scale=0.55,
            thickness=1,
            text_color=COLOR_WHITE,
            bg_color=(20, 20, 20),
            padding=5,
        )

        # ── Brush info (top-right) ────────────────────────────────────
        brush_label = f"Brush: {brush_thickness}px"
        (bw, _), _ = cv2.getTextSize(brush_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        put_text_with_bg(
            frame,
            brush_label,
            (w - bw - 24, 32),
            font_scale=0.6,
            thickness=1,
            text_color=COLOR_WHITE,
            bg_color=(20, 20, 20),
            padding=5,
        )
        # Colour swatch
        cv2.rectangle(
            frame,
            (w - 24, 10),
            (w - 8, 26),
            brush_color,
            cv2.FILLED,
        )

        # ── Controls legend (top-right, below brush info) ─────────────
        controls = [
            "[Q] Quit",
            "[S] Save",
            "[C] Clear",
            "[+/-] Brush",
        ]
        for i, ctrl in enumerate(controls):
            put_text_with_bg(
                frame, ctrl,
                (w - 110, 60 + i * 26),
                font_scale=0.45,
                thickness=1,
                text_color=COLOR_WHITE,
                bg_color=(20, 20, 20),
                padding=3,
            )

        # ── Live recognised text overlay ──────────────────────────────
        # Displayed prominently in the lower-centre of the frame so the
        # user sees the text while still looking at their hand.
        if recognized_text:
            put_multiline_text(
                frame,
                f"📝 {recognized_text}",
                origin=(10, h // 2),
                font_scale=1.4,
                thickness=3,
                text_color=COLOR_GREEN,
                bg_color=COLOR_BLACK,
                max_width_px=w - 30,
                padding=10,
            )

        return frame

    # ------------------------------------------------------------------

    def render_countdown(self, frame: np.ndarray, seconds_left: int):
        """Show a large countdown number (used during recognition delay)."""
        h, w = frame.shape[:2]
        text = str(seconds_left) if seconds_left > 0 else "GO!"
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = 4.0
        thick = 6
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        x = (w - tw) // 2
        y = (h + th) // 2
        cv2.putText(frame, text, (x, y), font, scale,
                    (0, 0, 0), thick + 4, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y), font, scale,
                    COLOR_YELLOW, thick, cv2.LINE_AA)
