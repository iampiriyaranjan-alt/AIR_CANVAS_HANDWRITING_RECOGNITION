"""
utils.py
--------
General utility helpers used across the project.
"""

import cv2
import numpy as np
from datetime import datetime


def put_text_with_bg(
    frame: np.ndarray,
    text: str,
    origin,            # (x, y) top-left of text
    font_scale: float = 0.7,
    thickness: int = 2,
    text_color=(255, 255, 255),
    bg_color=(0, 0, 0),
    padding: int = 6,
    font=cv2.FONT_HERSHEY_SIMPLEX,
) -> np.ndarray:
    """
    Draw text with a filled background rectangle for readability.

    Returns the frame with text drawn (in-place modification also occurs).
    """
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    # Background rectangle
    cv2.rectangle(
        frame,
        (x - padding, y - th - padding),
        (x + tw + padding, y + baseline + padding),
        bg_color,
        cv2.FILLED,
    )
    cv2.putText(frame, text, (x, y), font, font_scale, text_color, thickness,
                cv2.LINE_AA)
    return frame


def put_multiline_text(
    frame: np.ndarray,
    text: str,
    origin,
    font_scale: float = 1.0,
    thickness: int = 2,
    text_color=(0, 255, 0),
    bg_color=(0, 0, 0),
    max_width_px: int = 600,
    line_spacing: int = 10,
    padding: int = 8,
    font=cv2.FONT_HERSHEY_SIMPLEX,
) -> np.ndarray:
    """
    Render multi-line text wrapped at max_width_px with a background box.
    Used to display the live recognised text overlay on the canvas.
    """
    if not text:
        return frame

    words = text.split()
    lines = []
    current = ""

    for word in words:
        test = (current + " " + word).strip()
        (w, _), _ = cv2.getTextSize(test, font, font_scale, thickness)
        if w > max_width_px and current:
            lines.append(current)
            current = word
        else:
            current = test
    if current:
        lines.append(current)

    (_, line_h), baseline = cv2.getTextSize("Ag", font, font_scale, thickness)
    step = line_h + baseline + line_spacing

    x, y = origin
    box_h = step * len(lines) + padding * 2
    box_w = max_width_px + padding * 2

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x - padding, y - line_h - padding),
                  (x + box_w, y + box_h), bg_color, cv2.FILLED)
    alpha = 0.6
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    for i, line in enumerate(lines):
        cy = y + i * step
        cv2.putText(frame, line, (x, cy), font, font_scale,
                    text_color, thickness, cv2.LINE_AA)

    return frame


def timestamp_filename(prefix: str = "drawing", ext: str = "png") -> str:
    """Generate a timestamped filename, e.g. drawing_20240101_120000.png"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}.{ext}"


def draw_circle_indicator(frame, center, radius=12, color=(0, 255, 0), thickness=2):
    """Draw a targeting circle around the fingertip."""
    cv2.circle(frame, center, radius, color, thickness, cv2.LINE_AA)
    cv2.circle(frame, center, 3, color, cv2.FILLED, cv2.LINE_AA)
