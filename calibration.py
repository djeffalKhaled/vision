import json
import numpy as np


# Homography, Normalisation and DLT
def apply_homography(H, pts):
    pts = np.atleast_2d(np.asarray(pts, np.float64))
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return ph[:, :2] / ph[:, 2:3]


def _normalisation(pts):
    """Similarity T: centroid -> origin, mean distance -> sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def compute_homography(src, dst):
    """Homography H such that dst ~ H @ src (needs >= 4 point pairs)."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    assert len(src) >= 4 and len(src) == len(dst)
    Ts, Td = _normalisation(src), _normalisation(dst)
    s = apply_homography(Ts, src)
    d = apply_homography(Td, dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(rows))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]

# Corner order: the user clicks the corners of the PROJECTED application image in the fixed order
# top-left, top-right, bottom-right, bottom-left (the corner to click is highlighted on the board).
# The correspondence therefore comes from what is projected, not from where the corners fall in the
# camera image, so H gets the horizontal direction right whatever the camera position (in front of
# the board, behind the user, mirrored...). No extra x flip is needed after mapping.
CORNER_NAMES = ("top-left", "top-right", "bottom-right", "bottom-left")

# returns true if the 4 ordered points form a convex, non-degenerate quadrilateral
def is_convex_quad(q):
    sign = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        sign.append(cross)
    sign = np.array(sign)
    return bool(np.all(sign > 1e-6) or np.all(sign < -1e-6))

# Maps camera-image points to board points (and back).
class BoardMapper:
    
    def __init__(self, H_img2board, corners_img, board_w, board_h, legacy=False):
        self.legacy = legacy        # True: file made by the old calibration (corners sorted + x flip)
        self.H = np.asarray(H_img2board, np.float64)
        self.Hinv = np.linalg.inv(self.H)
        self.corners_img = np.asarray(corners_img, np.float64)
        self.board_w, self.board_h = board_w, board_h

    @staticmethod
    def from_corners(corners_img, board_w, board_h):
        # corners_img: the 4 corners of the projected application image, in CORNER_NAMES order.
        q = np.asarray(corners_img, np.float64)
        if q.shape != (4, 2) or not is_convex_quad(q):
            raise ValueError("Corners clicked in the wrong order or not a valid quadrilateral: retry")
        board = np.array([[0, 0], [board_w, 0], [board_w, board_h], [0, board_h]], float)
        return BoardMapper(compute_homography(q, board), q, board_w, board_h)

    def to_board(self, pt, flip_x=False):
        board = apply_homography(self.H, pt)[0]
        if flip_x:
            board[0] = self.board_w - board[0]
        return board

    def to_image(self, pt):
        return apply_homography(self.Hinv, pt)[0]

    def corner_error(self):
        # fit residual of the 4 calibration corners (board pixels).
        board = np.array([[0, 0], [self.board_w, 0],
                          [self.board_w, self.board_h], [0, self.board_h]], float)
        e = apply_homography(self.H, self.corners_img) - board
        return float(np.sqrt((e ** 2).sum(axis=1)).max())

    # saving  and loading from connfig
    def save(self, path):
        with open(path, "w") as f:
            json.dump({"H": self.H.tolist(), "corners_img": self.corners_img.tolist(),
                       "board_w": self.board_w, "board_h": self.board_h,
                       "corner_order": "projected"}, f, indent=2)

    @staticmethod
    def load(path):
        with open(path) as f:
            d = json.load(f)
        return BoardMapper(np.array(d["H"]), np.array(d["corners_img"]),
                           d["board_w"], d["board_h"], legacy=d.get("corner_order") != "projected")


# MAIN CALIBRATION WINDOW INTERFACE, RETURNS BOARDMAPPER AFTER USER CLICKS 4 BOARD CORNERS
def calibrate_interactive(get_frame, board_w, board_h, show_board=None, window="Calibration", window_pos=None):
    """Camera window in which the user clicks the 4 corners of the projected application image.

    show_board(i): called every frame so the board window keeps showing the calibration target with
    corner i highlighted (i = 4 when all corners are clicked).  Returns a BoardMapper, or None if cancelled.
    """
    import cv2
    from graphics import draw_line, fill_circle, put_text

    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(window)
    if window_pos is not None:
        cv2.moveWindow(window, int(window_pos[0]), int(window_pos[1]))
    cv2.setMouseCallback(window, on_mouse)
    mapper, error = None, ""
    while True:
        if show_board is not None:
            show_board(len(pts))
        frame = get_frame()
        if frame is None:
            if cv2.waitKey(30) == 27:
                break
            continue
        vis = frame.copy()
        for i in range(1, len(pts)):
            draw_line(vis, pts[i - 1], pts[i], (0, 255, 255), 2)
        if len(pts) == 4:
            draw_line(vis, pts[3], pts[0], (0, 255, 255), 2)
        for i, p in enumerate(pts):
            fill_circle(vis, p[0], p[1], 5, (0, 0, 255))
            put_text(vis, str(i + 1), p[0] + 8, p[1] - 8, 0.7, (0, 0, 255), 2)
        if len(pts) < 4:
            msg = f"Click corner {len(pts) + 1}/4: {CORNER_NAMES[len(pts)].upper()} of the projected image"
        else:
            msg = "Enter = accept | u = undo | r = reset | Esc = cancel"
        put_text(vis, msg, 10, 25, 0.6, (0, 255, 255), 2)
        if error:
            put_text(vis, error, 10, 50, 0.5, (0, 0, 255), 1)
        cv2.imshow(window, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            break
        if k == ord("r"):
            pts.clear()
        if k == ord("u") and pts:
            pts.pop()
        if k in (13, 10) and len(pts) == 4:
            try:
                mapper = BoardMapper.from_corners(pts, board_w, board_h)
                break
            except ValueError as e:
                error = str(e)
                pts.clear()
    cv2.destroyWindow(window)
    return mapper
