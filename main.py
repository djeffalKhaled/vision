"""Smart Interactive Whiteboard -- entry point.  Run:  python main.py

Mouse: left/right clicks act at the current hand-tracked pointer on the board.
Keys:   c = calibrate | d = camera/debug view | f = full screen on/off | q or Esc = quit
"""
import os
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("GLOG_minloglevel", "2")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import cv2

from config import Config
from calibration import BoardMapper, calibrate_interactive
from camera import Camera
from hand_tracking import MediaPipeFingerDetector, PointerFilter
from graphics import draw_line, circle_outline, fill_circle, put_text
from GUI import App
from pdf_document import browse_for_pdf, copy_to_clipboard

BOARD_WIN, DEBUG_WIN = "Board", "Camera view"


def debug_view(frame, detector, mapper, meas):
    vis = frame.copy()
    lms = detector.last_landmarks
    if lms is not None:
        for (x, y) in lms:
            fill_circle(vis, x, y, 3, (255, 200, 0))
        fill_circle(vis, lms[8][0], lms[8][1], 6, (0, 0, 255))   # index fingertip
    if mapper is not None:
        q = mapper.corners_img
        for i in range(4):
            draw_line(vis, q[i], q[(i + 1) % 4], (0, 255, 255), 2)
            put_text(vis, str(i + 1), q[i][0] + 6, q[i][1] - 6, 0.6, (0, 255, 255), 2)
    if meas is not None:
        circle_outline(vis, meas[0], meas[1], 12, (0, 0, 255), 2)
    put_text(vis, "d = close this view", 8, 20, 0.5, (255, 255, 255), 1)
    return vis


def screen_centre_pos(w, h):
    """Top-left position that centres a w x h window on the main screen (Windows), else None."""
    try:
        import ctypes
        sw, sh = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
        return max(0, (sw - w) // 2), max(0, (sh - h) // 2)
    except Exception:
        return None


def main():
    cfg = Config.load()
    app = App(cfg)
    cam = Camera(cfg)
    detector = MediaPipeFingerDetector(cfg)
    pfilter = PointerFilter(cfg.filt_min_alpha, cfg.filt_max_alpha, cfg.filt_speed_ref,
                            cfg.filt_dead_zone, cfg.hold_frames)

    mapper = BoardMapper.load(cfg.calib_path) if os.path.exists(cfg.calib_path) else None
    if mapper is not None and mapper.legacy:
        mapper = None               # made by the old calibration (sorted corners + x flip): not compatible
    if mapper is None:
        app.show_notice("Not calibrated: press c (or Settings > Calibrate camera)", 8)
    else:
        detector.set_roi_quad(mapper.corners_img)

    frame = meas = None
    debug_open = False

    # ---- mouse buttons trigger actions at the hand-tracked pointer -----------------------------
    mouse_clicks = []

    def on_board_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse_clicks.append("left")
        elif event == cv2.EVENT_RBUTTONDOWN:
            mouse_clicks.append("right")

    cv2.namedWindow(BOARD_WIN, cv2.WINDOW_NORMAL)
    cv2.moveWindow(BOARD_WIN, int(cfg.window_pos[0]), int(cfg.window_pos[1]))
    cv2.setMouseCallback(BOARD_WIN, on_board_mouse)
    fullscreen = bool(cfg.fullscreen)

    def apply_fullscreen():
        cv2.setWindowProperty(BOARD_WIN, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

    cv2.imshow(BOARD_WIN, app.render())
    apply_fullscreen()

    running = True
    while running:
        # camera -> fingertip (image px) -> homography -> board px -> filter -> pointer
        f = cam.read()
        if f is not None:
            frame = f
            meas = detector.detect(frame)
            board = None
            if meas is not None and mapper is not None:
                b = mapper.to_board(meas, flip_x=cfg.flip_x)
                if -40 <= b[0] <= cfg.board_w + 40 and -40 <= b[1] <= cfg.board_h + 40:
                    board = (min(max(b[0], 0), cfg.board_w - 1), min(max(b[1], 0), cfg.board_h - 1))
            pos, fresh = pfilter.update(board)
            app.set_pointer(pos, fresh)

        # Mouse buttons act on the same hand pointer shown on the board.
        while mouse_clicks:
            app.click(mouse_clicks.pop(0))

        # display
        cv2.imshow(BOARD_WIN, app.render())
        if app.flags["debug"] and frame is not None:
            if not debug_open:
                cv2.namedWindow(DEBUG_WIN)
                debug_open = True
            cv2.imshow(DEBUG_WIN, debug_view(frame, detector, mapper, meas))
        elif debug_open:
            cv2.destroyWindow(DEBUG_WIN)
            debug_open = False

        # keyboard: application commands only (clicks come from the remote)
        key_char = cv2.waitKeyEx(1) & 0xFF
        if key_char in (27, ord("q")):
            running = False
        elif key_char == ord("d"):
            app._toggle("debug")
        elif key_char == ord("f"):
            fullscreen = not fullscreen
            apply_fullscreen()
        elif key_char == ord("c") and "calibrate" not in app.requests:
            app.requests.append("calibrate")

        # requests from the interface
        while app.requests:
            r = app.requests.pop(0)
            if r == "quit":
                running = False
            elif r == "calibrate":
                m = calibrate_interactive(cam.read, cfg.board_w, cfg.board_h,
                                          show_board=lambda i: cv2.imshow(BOARD_WIN, app.calibration_pattern(i)),
                                          window_pos=screen_centre_pos(cfg.cam_w, cfg.cam_h))
                mouse_clicks.clear()                # board clicks made while calibrating are not commands
                if m is not None:
                    mapper = m
                    detector.set_roi_quad(mapper.corners_img)
                    mapper.save(cfg.calib_path)
                    pfilter.reset()
                    app.show_notice("Calibration saved")
                    print(f"calibration saved; corner fit error {mapper.corner_error():.3f} px")
            elif r == "browse_pdf":
                path = browse_for_pdf()
                mouse_clicks.clear()
                if path:
                    app.open_pdf(path)
            elif isinstance(r, tuple) and r[0] == "copy":
                try:
                    copy_to_clipboard(r[1])
                except Exception as e:
                    app.show_notice(f"Copy failed: {e}")

    cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
