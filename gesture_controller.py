"""
gesture_controller.py
---------------------
Debounces raw gesture classifications so that brief, noisy detections
don't trigger unintended state transitions.
"""

from collections import deque


class GestureController:
    """
    Smooths gesture detections by requiring a gesture to appear consistently
    across a rolling window before it is considered 'confirmed'.

    This prevents flickering between states when the classifier is briefly
    uncertain.
    """

    GESTURES = ('draw', 'pause', 'clear', 'recognize', 'unknown')

    def __init__(self, confirm_frames: int = 8):
        """
        Args:
            confirm_frames: How many consecutive frames with the same gesture
                            are required before it is reported as confirmed.
        """
        self._confirm_frames = confirm_frames
        self._history: deque = deque(maxlen=confirm_frames)
        self._confirmed: str = 'unknown'
        self._prev_confirmed: str = 'unknown'

    # ------------------------------------------------------------------

    def update(self, raw_gesture: str) -> str:
        """
        Feed a raw gesture label and get back the debounced confirmed gesture.

        Args:
            raw_gesture: One of the strings returned by HandTracker.get_gesture().

        Returns:
            The confirmed gesture string.
        """
        self._history.append(raw_gesture)

        if len(self._history) == self._confirm_frames:
            # Confirm only if ALL recent frames agree
            if all(g == self._history[0] for g in self._history):
                self._prev_confirmed = self._confirmed
                self._confirmed = self._history[0]

        return self._confirmed

    @property
    def confirmed(self) -> str:
        """The most recently confirmed gesture."""
        return self._confirmed

    def just_changed(self) -> bool:
        """True if the confirmed gesture changed on the last update() call."""
        return self._confirmed != self._prev_confirmed

    def reset(self):
        self._history.clear()
        self._confirmed = 'unknown'
        self._prev_confirmed = 'unknown'
