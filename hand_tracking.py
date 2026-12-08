# Index-finger tracking with MediaPipe Hands. Pointer = landmark 8 (index tip).
# Also holds PointerFilter, the smoothing applied to the pointer in board coordinates.
import mediapipe as mp
import numpy as np

INDEX_TIP = 8


def point_in_convex_quad(p, q):
    sgn = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        sgn.append((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
    return all(s >= 0 for s in sgn) or all(s <= 0 for s in sgn)


class MediaPipeFingerDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=int(cfg.hand_max_hands),
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5)
        self.last_landmarks = None
        self._roi = None

    def set_roi_quad(self, corners_img):
        self._roi = None if corners_img is None else np.asarray(corners_img, float)

    def detect(self, frame):
        h, w = frame.shape[:2]
        res = self.hands.process(np.ascontiguousarray(frame[..., ::-1]))  # BGR -> RGB
        self.last_landmarks = None
        best = None
        for hand in res.multi_hand_landmarks or []:
            pts = [(l.x * w, l.y * h) for l in hand.landmark]
            tip = pts[INDEX_TIP]
            inside = self._roi is None or point_in_convex_quad(tip, self._roi)
            if best is None or (inside and not best[2]):
                best = (pts, tip, inside)
        if best is None:
            return None
        self.last_landmarks = best[0]
        return best[1]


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
