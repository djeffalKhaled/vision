# Index-finger tracking with MediaPipe HandLandmarker. Pointer = landmark 8 (index tip).
# Also holds PointerFilter, the smoothing applied to the pointer in board coordinates.
import os
import time
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
INDEX_TIP = 8
MODEL_PATH = os.path.join("models", "hand_landmarker.task")
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("You need to download hand landmarker under https://storage.googleapis.com/mediapipe-models/hand_landmarker/""hand_landmarker/float16/latest/hand_landmarker.task")
    return MODEL_PATH


def point_in_convex_quad(p, q):
    sgn = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        sgn.append((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
    return all(s >= 0 for s in sgn) or all(s <= 0 for s in sgn)


class MediaPipeFingerDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,      # tracks between frames, like the old API
            num_hands=int(cfg.hand_max_hands),
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_landmarks = None
        self._roi = None
        self._last_ts = -1

    def set_roi_quad(self, corners_img):
        self._roi = None if corners_img is None else np.asarray(corners_img, float)

    def detect(self, frame):
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(frame[..., ::-1])    # BGR -> RGB
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = int(time.monotonic() * 1000)               # VIDEO mode needs increasing timestamps
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts
        res = self.landmarker.detect_for_video(image, ts)

        self.last_landmarks = None
        best = None
        for hand in res.hand_landmarks:
            pts = [(l.x * w, l.y * h) for l in hand]
            tip = pts[INDEX_TIP]
            inside = self._roi is None or point_in_convex_quad(tip, self._roi)
            if best is None or (inside and not best[2]):
                best = (pts, tip, inside)
        if best is None:
            return None
        self.last_landmarks = best[0]
        return best[1]

    def close(self):
        self.landmarker.close()

class PointerFilter:
    """Speed-adaptive exponential smoothing + dead zone + loss tolerance (board coordinates)."""

    def __init__(self, min_alpha=0.25, max_alpha=0.85, speed_ref=120.0,
                 dead_zone=3.0, hold=8):
        self.min_a, self.max_a = min_alpha, max_alpha
        self.speed_ref, self.dead, self.hold = speed_ref, dead_zone, hold
        self.pos = None
        self.lost = 0

    def reset(self):
        self.pos, self.lost = None, 0

    def update(self, meas):
        """meas: (x, y) or None. Returns (position or None, is_fresh)."""
        if meas is None:
            self.lost += 1
            if self.lost > self.hold:
                self.pos = None
            return self.pos, False
        self.lost = 0
        m = np.asarray(meas, float)
        if self.pos is None:
            self.pos = m
            return self.pos, True
        dist = float(np.hypot(*(m - self.pos)))
        if dist < self.dead:
            return self.pos, True
        a = self.min_a + (self.max_a - self.min_a) * min(dist / self.speed_ref, 1.0)
        self.pos = self.pos + a * (m - self.pos)
        return self.pos, True
