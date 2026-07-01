"""
app.py  –  Air Canvas
- OCR only runs AFTER you lift your pen (pause/unknown), never while drawing
- 3-finger gesture = erase mode (draws in black to erase)
- Grace period prevents broken strokes
"""

import argparse, sys, time, threading
import cv2, numpy as np

from hand_tracker       import HandTracker
from canvas             import Canvas
from gesture_controller import GestureController
from recognizer         import Recognizer
from ui                 import UI
from utils              import draw_circle_indicator, timestamp_filename

COLORS = {
    '1': (0,   0,   255),
    '2': (0,   255, 0  ),
    '3': (255, 100, 0  ),
    '4': (0,   220, 255),
    '5': (255, 0,   255),
}
DEFAULT_COLOR     = COLORS['1']
DEFAULT_THICKNESS = 10

HAND_LOSS_GRACE   = 15    # frames to tolerate lost detection mid-stroke
MIN_STROKE_PX     = 120   # minimum ink length before OCR is even attempted
OCR_DELAY_AFTER_PAUSE = 0.6  # seconds after pen-lift before OCR fires
ERASER_THICKNESS  = 40    # how thick the erase stroke is

MIN_MOVE_PX  = 6    # finger must move at least this many pixels to draw
MAX_JUMP_PX  = 80   # jumps larger than this = new stroke (prevents rubber-band lines)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--camera",         type=int, default=0)
    p.add_argument("--width",          type=int, default=1280)
    p.add_argument("--height",         type=int, default=720)
    p.add_argument("--no-recognition", action="store_true")
    return p.parse_args()


def _total_ink_length(canvas) -> float:
    total = 0.0
    for stroke in canvas._strokes:
        if len(stroke) < 2: continue
        pts = np.array(stroke, dtype=np.float32)
        total += float(np.sum(np.hypot(np.diff(pts[:,0]), np.diff(pts[:,1]))))
    return total


class AirCanvasApp:

    def __init__(self, args):
        self.args = args

        self.cap = cv2.VideoCapture(args.camera)
        if not self.cap.isOpened():
            print(f"[ERROR] Cannot open camera {args.camera}"); sys.exit(1)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[App] Camera {self.W}×{self.H}")

        self.tracker    = HandTracker(smooth_window=6)
        self.canvas     = Canvas(self.W, self.H, DEFAULT_COLOR, DEFAULT_THICKNESS)
        self.gestures   = GestureController(confirm_frames=6)
        self.ui         = UI(self.W, self.H)
        self.recognizer = Recognizer() if not args.no_recognition else None

        # OCR state
        self.recognized_text   = ""
        self._ocr_lock         = threading.Lock()
        self._ocr_busy         = False

        # KEY CHANGE: OCR only fires after pen is lifted, not during drawing
        self._pen_lifted_time  = None   # timestamp when drawing last stopped
        self._ocr_triggered    = False  # so we fire OCR only once per pen-lift

        # Pinch
        self._pinch_start   = 0.0
        self._pinch_pending = False

        # Grace period
        self._hand_loss_frames = 0
        self._last_fx = 0
        self._last_fy = 0
        self._in_draw_mode  = False
        self._in_erase_mode = False

        # Save original color/thickness for restoring after erase
        self._saved_color     = DEFAULT_COLOR
        self._saved_thickness = DEFAULT_THICKNESS

        # Movement tracking – drawing only happens when finger actually moves
        self._last_drawn_fx: int = -999
        self._last_drawn_fy: int = -999

    # ── OCR ───────────────────────────────────────────────────────────

    def _run_ocr_async(self):
        """Run OCR in background. Called only after pen is lifted."""
        if self.recognizer is None or self._ocr_busy:
            return
        if _total_ink_length(self.canvas) < MIN_STROKE_PX:
            return   # not enough ink – stay silent
        self._ocr_busy = True
        self.ui.set_status('Recognising')
        img = self.canvas.export_image()

        def _worker():
            text = self.recognizer.recognize(img)
            with self._ocr_lock:
                # Only update if we got something meaningful
                if text and not all(c in '?!.,; ' for c in text):
                    self.recognized_text = text
                # If garbage / empty, keep the last good result
            self._ocr_busy = False
            self.ui.set_status('Ready')

        threading.Thread(target=_worker, daemon=True).start()

    # ── Erase mode ────────────────────────────────────────────────────

    def _enter_erase(self):
        if not self._in_erase_mode:
            self._saved_color     = self.canvas.color
            self._saved_thickness = self.canvas.thickness
            self.canvas.set_color((0, 0, 0))          # black = erase
            self.canvas.set_thickness(ERASER_THICKNESS)
            self._in_erase_mode = True

    def _exit_erase(self):
        if self._in_erase_mode:
            self.canvas.set_color(self._saved_color)
            self.canvas.set_thickness(self._saved_thickness)
            self._in_erase_mode = False

    # ── Keys ──────────────────────────────────────────────────────────

    def _handle_key(self, key: int) -> bool:
        if key in (ord('q'), ord('Q'), 27):  return False
        if key in (ord('c'), ord('C')):
            self.canvas.clear()
            self.recognized_text = ""
            self.ui.set_status('Cleared')
        elif key in (ord('s'), ord('S')):
            print(f"[App] Saved → {self.canvas.save(timestamp_filename())}")
        elif key in (ord('r'), ord('R')):
            self._run_ocr_async()
        elif key in (ord('+'), ord('=')):
            self.canvas.set_thickness(self.canvas.thickness + 2)
        elif key == ord('-'):
            self.canvas.set_thickness(max(2, self.canvas.thickness - 2))
        elif chr(key) in COLORS:
            self._exit_erase()
            self.canvas.set_color(COLORS[chr(key)])
            self._saved_color = COLORS[chr(key)]
        return True

    # ── Main loop ─────────────────────────────────────────────────────

    def run(self):
        print("[App] Running – Q/ESC to quit")
        WIN = "Air Canvas"
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

        fps_t = time.time(); fps_n = 0; fps = 0

        while True:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.01); continue

            frame = cv2.flip(frame, 1)

            # ── Tracking ─────────────────────────────────────────────
            fx, fy      = self.tracker.process(frame)
            raw_gesture = self.tracker.get_gesture()
            gesture     = self.gestures.update(raw_gesture)

            # ── Grace period ──────────────────────────────────────────
            if fx is not None:
                self._hand_loss_frames = 0
                self._last_fx, self._last_fy = fx, fy
            else:
                self._hand_loss_frames += 1
                if self._hand_loss_frames <= HAND_LOSS_GRACE:
                    fx, fy = self._last_fx, self._last_fy

            # ── Gesture actions ───────────────────────────────────────

            # ── DRAW (index only) ─────────────────────────────────────
            if gesture == 'draw' and fx is not None:
                self._exit_erase()
                self._in_draw_mode  = True
                self._in_erase_mode = False

                # Calculate how far finger moved since last frame
                dist = ((fx - self._last_drawn_fx) ** 2 +
                        (fy - self._last_drawn_fy) ** 2) ** 0.5

                if dist >= MIN_MOVE_PX:          # only draw if finger actually moved
                    # Clamp max jump distance to prevent rubber-band lines
                    if dist <= MAX_JUMP_PX:
                        self._pen_lifted_time = None
                        self._ocr_triggered   = False
                        self.canvas.add_point(fx, fy)
                    else:
                        # Too big a jump = hand re-appeared far away → start new stroke
                        self.canvas.end_stroke()
                        self.canvas.start_stroke(fx, fy)

                    self._last_drawn_fx = fx
                    self._last_drawn_fy = fy

                self.ui.set_status('Drawing')
                draw_circle_indicator(frame, (fx, fy), color=(0, 200, 80))

            # ── ERASE (index + middle + ring) ─────────────────────────
            elif gesture == 'erase' and fx is not None:
                self._enter_erase()
                self._in_draw_mode = False

                dist = ((fx - self._last_drawn_fx) ** 2 +
                        (fy - self._last_drawn_fy) ** 2) ** 0.5

                if dist >= MIN_MOVE_PX and dist <= MAX_JUMP_PX:
                    self.canvas.add_point(fx, fy)
                    self._last_drawn_fx = fx
                    self._last_drawn_fy = fy

                self.ui.set_status('Erasing')
                cv2.circle(frame, (fx, fy), ERASER_THICKNESS // 2,
                           (0, 0, 200), 2, cv2.LINE_AA)
                self._pen_lifted_time = None
                self._ocr_triggered   = False

            # ── PAUSE (index + middle) ────────────────────────────────
            elif gesture == 'pause':
                was_drawing = self._in_draw_mode or self._in_erase_mode
                self.canvas.end_stroke()
                self._exit_erase()
                self._in_draw_mode  = False
                self._in_erase_mode = False
                self._last_drawn_fx = -999
                self._last_drawn_fy = -999
                self.ui.set_status('Paused')
                if fx is not None:
                    draw_circle_indicator(frame, (fx, fy), color=(0, 200, 220))
                # Start the post-lift OCR timer
                if was_drawing and self._pen_lifted_time is None:
                    self._pen_lifted_time = time.time()
                    self._ocr_triggered   = False

            # ── CLEAR (open palm) ─────────────────────────────────────
            elif gesture == 'clear':
                self.canvas.clear()
                self.recognized_text = ""
                self._exit_erase()
                self._in_draw_mode  = False
                self._in_erase_mode = False
                self._pen_lifted_time = None
                self._last_drawn_fx = -999
                self._last_drawn_fy = -999
                self.ui.set_status('Cleared')

            # ── RECOGNISE (pinch) ─────────────────────────────────────
            elif gesture == 'recognize':
                self.canvas.end_stroke()
                self._exit_erase()
                self._in_draw_mode  = False
                self._in_erase_mode = False
                if not self._pinch_pending:
                    self._pinch_start   = time.time()
                    self._pinch_pending = True
                elif time.time() - self._pinch_start >= 1.0:
                    self._run_ocr_async()
                    self._pinch_pending = False

            # ── UNKNOWN / hand lost ───────────────────────────────────
            else:
                beyond_grace = self._hand_loss_frames > HAND_LOSS_GRACE
                if beyond_grace:
                    was_drawing = self._in_draw_mode or self._in_erase_mode
                    self.canvas.end_stroke()
                    self._exit_erase()
                    self._in_draw_mode  = False
                    self._in_erase_mode = False
                    if was_drawing and self._pen_lifted_time is None:
                        self._pen_lifted_time = time.time()
                        self._ocr_triggered   = False
                    if not self._ocr_busy:
                        self.ui.set_status('Ready')
                self._pinch_pending = False

            # ── Post-lift OCR (fires once, after a short delay) ───────
            # This is the ONLY place live OCR runs — NEVER while drawing
            if (self._pen_lifted_time is not None and
                    not self._ocr_triggered and
                    not self._ocr_busy and
                    not self._in_draw_mode and
                    not self._in_erase_mode and
                    time.time() - self._pen_lifted_time >= OCR_DELAY_AFTER_PAUSE):
                self._ocr_triggered   = True
                self._run_ocr_async()

            # ── Render ───────────────────────────────────────────────
            blended = self.canvas.overlay(frame)
            with self._ocr_lock:
                display_text = self.recognized_text
            self.ui.render(blended, gesture, display_text,
                           self._saved_color, self.canvas.thickness)

            # FPS
            fps_n += 1
            if time.time() - fps_t >= 1.0:
                fps = fps_n; fps_n = 0; fps_t = time.time()
            cv2.putText(blended, f"FPS:{fps}", (10, self.H - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160,160,160), 1)

            cv2.imshow(WIN, blended)
            key = cv2.waitKey(1) & 0xFF
            if key != 255 and not self._handle_key(key):
                break

        self.cap.release()
        cv2.destroyAllWindows()
        print("[App] Done.")


if __name__ == "__main__":
    app = AirCanvasApp(parse_args())
    app.run()
