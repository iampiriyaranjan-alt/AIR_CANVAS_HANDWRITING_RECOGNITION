"""
hand_tracker.py
---------------
Handles hand detection and landmark tracking using MediaPipe.
Compatible with both old mediapipe (<0.10) and new mediapipe (>=0.10)
which uses the Tasks API instead of mp.solutions.
"""

import cv2
import numpy as np
from collections import deque

# ── Detect which MediaPipe API is available ───────────────────────────────────
import mediapipe as mp

_USE_TASKS_API = False
try:
    # New API (mediapipe >= 0.10)
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
    import urllib.request, os, pathlib
    _USE_TASKS_API = True
except Exception:
    _USE_TASKS_API = False


def _download_model(dest: str = "hand_landmarker.task"):
    """Download the MediaPipe hand landmarker model if not already present."""
    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    if not pathlib.Path(dest).exists():
        print(f"[HandTracker] Downloading hand landmarker model → {dest} …")
        urllib.request.urlretrieve(url, dest)
        print("[HandTracker] Model downloaded.")
    return dest


class HandTracker:
    """
    Detects and tracks hand landmarks using MediaPipe.
    Automatically selects the correct API based on installed version.
    Smooths the index fingertip position over a rolling window.
    """

    # Landmark indices (same for both APIs)
    INDEX_TIP  = 8;  INDEX_PIP  = 6
    MIDDLE_TIP = 12; MIDDLE_PIP = 10
    RING_TIP   = 16; RING_PIP   = 14
    PINKY_TIP  = 20; PINKY_PIP  = 18
    THUMB_TIP  = 4;  THUMB_IP   = 3
    WRIST      = 0

    def __init__(self, smooth_window: int = 5, max_hands: int = 1):
        self._x_buf: deque = deque(maxlen=smooth_window)
        self._y_buf: deque = deque(maxlen=smooth_window)
        self.landmarks = None
        self.hand_detected = False
        self._use_tasks = _USE_TASKS_API

        if self._use_tasks:
            self._init_tasks_api(max_hands)
        else:
            self._init_legacy_api(max_hands)

    # ── Initialisation ────────────────────────────────────────────────

    def _init_legacy_api(self, max_hands: int):
        """Old mp.solutions.hands path (mediapipe < 0.10)."""
        print("[HandTracker] Using legacy mp.solutions API")
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
        self._latest_result = None

    def _init_tasks_api(self, max_hands: int):
        """New Tasks API path (mediapipe >= 0.10)."""
        print("[HandTracker] Using new Tasks API")
        model_path = _download_model()

        base_opts = mp_python.BaseOptions(model_asset_path=model_path)
        opts = HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._landmarker = HandLandmarker.create_from_options(opts)
        self._latest_result = None

    # ── Public API ────────────────────────────────────────────────────

    def process(self, frame: np.ndarray):
        """
        Run hand detection on a BGR frame.
        Returns (smoothed_x, smoothed_y) or (None, None).
        """
        if self._use_tasks:
            return self._process_tasks(frame)
        else:
            return self._process_legacy(frame)

    def _process_legacy(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        rgb.flags.writeable = True

        h, w = frame.shape[:2]
        if results.multi_hand_landmarks:
            self.hand_detected = True
            hand = results.multi_hand_landmarks[0]
            self.landmarks = hand.landmark
            tip = hand.landmark[self.INDEX_TIP]
            return self._smooth(int(tip.x * w), int(tip.y * h))
        else:
            self.hand_detected = False
            self.landmarks = None
            return None, None

    def _process_tasks(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if result.hand_landmarks:
            self.hand_detected = True
            lm_list = result.hand_landmarks[0]
            self.landmarks = lm_list          # list of NormalizedLandmark
            tip = lm_list[self.INDEX_TIP]
            return self._smooth(int(tip.x * w), int(tip.y * h))
        else:
            self.hand_detected = False
            self.landmarks = None
            return None, None

    def _smooth(self, x: int, y: int):
        self._x_buf.append(x)
        self._y_buf.append(y)
        return int(np.mean(self._x_buf)), int(np.mean(self._y_buf))

    # ── Gesture classification ────────────────────────────────────────

    def get_gesture(self) -> str:
        """
        Returns:
            'draw'      – index finger only
            'pause'     – index + middle fingers
            'erase'     – index + middle + ring fingers  ← NEW
            'clear'     – all 4 fingers (open palm)
            'recognize' – pinch (thumb + index close)
            'unknown'   – anything else
        """
        if self.landmarks is None:
            return 'unknown'

        lm = self.landmarks

        def y(idx): return lm[idx].y
        def x(idx): return lm[idx].x

        index_up  = y(self.INDEX_TIP)  < y(self.INDEX_PIP)
        middle_up = y(self.MIDDLE_TIP) < y(self.MIDDLE_PIP)
        ring_up   = y(self.RING_TIP)   < y(self.RING_PIP)
        pinky_up  = y(self.PINKY_TIP)  < y(self.PINKY_PIP)

        pinch_dist = (
            (x(self.THUMB_TIP) - x(self.INDEX_TIP)) ** 2 +
            (y(self.THUMB_TIP) - y(self.INDEX_TIP)) ** 2
        ) ** 0.5

        if pinch_dist < 0.05:
            return 'recognize'
        if index_up and middle_up and ring_up and pinky_up:
            return 'clear'
        if index_up and middle_up and ring_up and not pinky_up:
            return 'erase'          # 3 fingers = erase mode
        if index_up and middle_up and not ring_up and not pinky_up:
            return 'pause'
        if index_up and not middle_up:
            return 'draw'
        return 'unknown'
