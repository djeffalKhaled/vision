# Index-finger tracking with MediaPipe Hands. Pointer = landmark 8 (index tip).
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
    last_mask = None

    def __init__(self, cfg):
        self.cfg = cfg
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=int(cfg.hand_max_hands),
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5)
        self.last_landmarks = None
        self._roi = None
        self.smooth = float(getattr(cfg, "finger_smooth", 0.3)) 
        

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