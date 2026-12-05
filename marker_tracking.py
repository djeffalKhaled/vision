# Color marker detection and pointer filtering (to be used for a laser poijnter)
import cv2
import numpy as np

KERNEL = np.ones((3, 3), np.uint8)

class MarkerDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.last_mask = None

    def set_roi_quad(self, corners_img):
        pass

    def detect(self, frame):
        """frame: BGR image. Returns (x, y) in full-resolution pixels or None."""
        c = self.cfg
        st = max(1, int(c.detect_stride))
        hsv = cv2.cvtColor(frame[::st, ::st], cv2.COLOR_BGR2HSV_FULL)   # H, S, V all 0..255

        h_min = (c.h_min % 360) * 255 / 360
        h_max = (c.h_max % 360) * 255 / 360
        lo_s, lo_v = c.s_min * 255, c.v_min * 255

        if h_min <= h_max:
            mask = cv2.inRange(hsv, (h_min, lo_s, lo_v), (h_max, 255, 255))
        else:                                # hue range wraps around 0 (red)
            mask = (cv2.inRange(hsv, (h_min, lo_s, lo_v), (255, 255, 255)) |
                    cv2.inRange(hsv, (0, lo_s, lo_v), (h_max, 255, 255)))

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        self.last_mask = mask

        # robust centroid: median, keep pixels near it, mean of those
        ys, xs = np.nonzero(mask)
        if xs.size < c.min_area:
            return None
        cx, cy = np.median(xs), np.median(ys)
        radius = 40.0 / st
        for _ in range(2):
            keep = (xs - cx) ** 2 + (ys - cy) ** 2 <= radius ** 2
            if keep.sum() < c.min_area:
                return None
            cx, cy = xs[keep].mean(), ys[keep].mean()
        return float(cx * st), float(cy * st)

    def mask_fullres(self, shape):
        """Last mask resized to the frame size (for the debug view)."""
        h, w = shape[:2]
        return cv2.resize(self.last_mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0


class PointerFilter:
    """Speed-adaptive exponential smoothing + dead zone + loss tolerance."""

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