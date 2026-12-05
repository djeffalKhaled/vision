"""Smart Interactive Whiteboard -- entry point.  Run:  python main.py

Keys: m = switch tracking (marker / finger) | c = calibrate | d = camera/debug view | f = full screen
      Left/Right arrows (or z / x) = clicks | q or Esc = quit
Debug view: click on the marker in the camera image to learn its colour.
"""
import os
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("GLOG_minloglevel", "2")
os.chdir(os.path.dirname(os.path.abspath(__file__)))  

import numpy as np
import cv2

from config import Config
from calibration import BoardMapper, calibrate_interactive
from camera import Camera
from marker_tracking import MarkerDetector, PointerFilter
from hand_tracking import MediaPipeFingerDetector
from graphics import draw_line, circle_outline, fill_circle, put_text
from GUI import App

BOARD_WIN, DEBUG_WIN = "Board", "Camera view"


def debug_view(frame, detector, mapper, meas):
    vis = frame.copy()
    if detector.last_mask is not None:
        m = detector.mask_fullres(vis.shape)
        vis[m] = (0.4 * vis[m] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    lms = getattr(detector, "last_landmarks", None)
    if lms is not None:
        for (x, y) in lms:
            fill_circle(vis, x, y, 3, (255, 200, 0))
        fill_circle(vis, lms[8][0], lms[8][1], 6, (0, 0, 255))   # index fingertip
    if mapper is not None:
        q = mapper.corners_img
        for i in range(4):
            draw_line(vis, q[i], q[(i + 1) % 4], (0, 255, 255), 2)
    if meas is not None:
        circle_outline(vis, meas[0], meas[1], 12, (0, 0, 255), 2)
    put_text(vis, "click on the marker to learn its colour", 8, 20, 0.5, (255, 255, 255), 1)
    return vis


def main():
    cfg = Config.load()
    app = App(cfg)
    cam = Camera(cfg)
    detectors = {"marker": MarkerDetector(cfg), "finger": MediaPipeFingerDetector(cfg)}
    pfilter = PointerFilter(cfg.filt_min_alpha, cfg.filt_max_alpha, cfg.filt_speed_ref,
                            cfg.filt_dead_zone, cfg.hold_frames)

    def set_rois(corners):
        for d in detectors.values():
            d.set_roi_quad(corners)

    mapper = BoardMapper.load(cfg.calib_path) if os.path.exists(cfg.calib_path) else None
    if mapper is not None:
        set_rois(mapper.corners_img)

    last_mode = app.flags["tracking"]
    frame = meas = None
    debug_open = False

    def on_debug_mouse(event, x, y, flags, param):
        """Learn the marker colour from a clicked pixel (median of a 7x7 patch)."""
        if event != cv2.EVENT_LBUTTONDOWN or frame is None or app.flags["tracking"] == "finger":
            return
        patch = frame[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
        hsv = cv2.cvtColor(patch.astype(np.float32) / 255.0, cv2.COLOR_BGR2HSV)
        hm, sm, vm = (float(np.median(hsv[..., i])) for i in range(3))
        cfg.h_min, cfg.h_max = (hm - 28) % 360, (hm + 28) % 360
        cfg.s_min, cfg.v_min = max(0.25, sm - 0.3), max(0.2, vm - 0.3)
        cfg.save()
        print(f"marker colour learned: hue={hm:.0f} s={sm:.2f} v={vm:.2f}")

    cv2.namedWindow(BOARD_WIN, cv2.WINDOW_NORMAL)

    running = True
    while running:
        # camera -> detection -> board coordinates -> pointer
        f = cam.read()
        if f is not None:
            frame = f
            mode = app.flags["tracking"]
            if mode != last_mode:
                pfilter.reset()
                last_mode = mode
            meas = detectors.get(mode, detectors["marker"]).detect(frame)
            board = None
            if meas is not None and mapper is not None:
                b = mapper.to_board(meas)
                b = (cfg.board_w - b[0], b[1])      # flip x to match the projector orientation
                if -40 <= b[0] <= cfg.board_w + 40 and -40 <= b[1] <= cfg.board_h + 40:
                    board = (min(max(b[0], 0), cfg.board_w - 1), min(max(b[1], 0), cfg.board_h - 1))
            pos, fresh = pfilter.update(board)
            app.set_pointer(pos, fresh)

        # display
        cv2.imshow(BOARD_WIN, app.render())
        if app.flags["debug"] and frame is not None:
            if not debug_open:
                cv2.namedWindow(DEBUG_WIN)
                cv2.setMouseCallback(DEBUG_WIN, on_debug_mouse)
                debug_open = True
            detector = detectors.get(app.flags["tracking"], detectors["marker"])
            cv2.imshow(DEBUG_WIN, debug_view(frame, detector, mapper, meas))
        elif debug_open:
            cv2.destroyWindow(DEBUG_WIN)
            debug_open = False

        # keyboard controls
        key = cv2.waitKeyEx(1)
        key_char = key & 0xFF
        # Left / Right arrows
        if key in (2424832, 65361, 63234) or key_char == ord("z"):
            app.click("left")
        elif key in (2555904, 65363, 63235) or key_char == ord("x"):
            app.click("right")
        elif key_char in (27, ord("q")):
            running = False

        elif key_char == ord("m"):
            app.flags["tracking"] = cfg.tracking = (
                "finger" if app.flags["tracking"] == "marker" else "marker"
            )
        elif key_char == ord("d"):
            app._toggle("debug")
        elif key_char == ord("f"):
            cv2.setWindowProperty(
                BOARD_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )
        elif key_char == ord("c") and "calibrate" not in app.requests:
            app.requests.append("calibrate")

        # requests from the interface
        while app.requests:
            r = app.requests.pop(0)
            if r == "quit":
                running = False
            elif r == "calibrate":
                m = calibrate_interactive(cam.read, cfg.board_w, cfg.board_h)
                if m is not None:
                    mapper = m
                    set_rois(mapper.corners_img)
                    mapper.save(cfg.calib_path)
                    pfilter.reset()
                    print(f"calibration saved; corner fit error {mapper.corner_error():.3f} px")

    cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()