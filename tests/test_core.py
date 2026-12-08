"""Headless tests (no camera, no window):  python tests/test_core.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pymupdf
from config import Config
from calibration import compute_homography, apply_homography, BoardMapper, is_convex_quad
from hand_tracking import PointerFilter, point_in_convex_quad
from GUI import App, TOP, text_box


def test_homography_roundtrip():
    rs = np.random.RandomState(0)
    Ht = np.array([[1.1, 0.12, 40], [-0.08, 0.95, 25], [1e-4, 2e-4, 1.0]])
    src = rs.rand(4, 2) * [640, 480]
    dst = apply_homography(Ht, src)
    H = compute_homography(src, dst)
    pts = rs.rand(50, 2) * [640, 480]
    err = np.abs(apply_homography(H, pts) - apply_homography(Ht, pts)).max()
    assert err < 1e-6, err


def _x_direction(corners_img):
    """Board-x change when the fingertip moves from the board's left half to its right half."""
    m = BoardMapper.from_corners(corners_img, 1280, 720)
    left = m.to_image((320, 360))                   # where these board points appear in the camera image
    right = m.to_image((960, 360))
    return m.to_board(right)[0] - m.to_board(left)[0], m


def test_x_axis_follows_the_projection():
    """Corners are clicked in projected order (TL, TR, BR, BL): moving right on the board must move the
    cursor right, whether the camera sees the board straight or mirrored (camera facing the user)."""
    straight = [(100, 80), (540, 95), (560, 400), (90, 385)]          # TL appears at image left
    mirrored = [(540, 95), (100, 80), (90, 385), (560, 400)]          # TL appears at image right
    for corners in (straight, mirrored):
        dx, m = _x_direction(corners)
        assert dx > 600, dx                                           # +640 board px, same direction
        assert m.corner_error() < 1e-6
        assert np.allclose(m.to_board(corners[0]), (0, 0), atol=1e-6)
        assert np.allclose(m.to_board(corners[2]), (1280, 720), atol=1e-6)


def test_flip_x_reverses_only_horizontal_mapping():
    m = BoardMapper.from_corners([(100, 80), (540, 95), (560, 400), (90, 385)], 1280, 720)
    left = m.to_image((320, 360))
    right = m.to_image((960, 360))
    normal_left, normal_right = m.to_board(left), m.to_board(right)
    flipped_left = m.to_board(left, flip_x=True)
    flipped_right = m.to_board(right, flip_x=True)
    assert normal_right[0] > normal_left[0]
    assert flipped_right[0] < flipped_left[0]
    assert np.allclose(flipped_left[1], normal_left[1])
    assert np.allclose(flipped_right[1], normal_right[1])


def test_wrong_click_order_rejected():
    crossed = [(100, 80), (560, 400), (540, 95), (90, 385)]           # TL, BR, TR, BL -> self-crossing
    assert not is_convex_quad(np.array(crossed, float))
    try:
        BoardMapper.from_corners(crossed, 1280, 720)
        raise AssertionError("crossed corners accepted")
    except ValueError:
        pass


def test_calibration_file_roundtrip_and_legacy():
    m = BoardMapper.from_corners([(100, 80), (540, 95), (560, 400), (90, 385)], 1280, 720)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "calibration.json")
        m.save(p)
        m2 = BoardMapper.load(p)
        assert not m2.legacy and np.allclose(m2.H, m.H)
        import json
        data = json.load(open(p)); del data["corner_order"]; json.dump(data, open(p, "w"))
        assert BoardMapper.load(p).legacy                             # old file -> must recalibrate


def test_point_in_quad():
    q = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_convex_quad((5, 5), q) and not point_in_convex_quad((15, 5), q)


def test_pointer_filter():
    f = PointerFilter(dead_zone=3.0, hold=2)
    assert f.update((100, 100))[0].tolist() == [100, 100]
    assert f.update((101, 101))[0].tolist() == [100, 100]             # dead zone: tremor ignored
    p, fresh = f.update((300, 100))                                    # fast move: follows mostly
    assert fresh and 200 < p[0] < 300 and p[1] == 100
    for _ in range(2):
        assert f.update(None)[0] is not None                           # short loss: position kept
    assert f.update(None)[0] is None
    f.reset(); f.update((0, 0))
    p = f.update((20, 0))[0]                                           # slow move: strong smoothing
    assert 0 < p[0] < 10


def make_app():
    cfg = Config()
    cfg.pdf_dirs = []
    return App(cfg)


def stroke(app, pts):
    app.set_pointer(pts[0]); app.click("left")
    for p in pts[1:]: app.set_pointer(p)
    app.click("left")


def test_app_pages_and_drawing():
    app = make_app()
    app.set_pointer((300, 300)); app.click("left")                   # Draw card
    assert app.page == "draw"
    stroke(app, [(300, 300), (500, 400), (700, 300)])
    assert not app.canvas.empty() and len(app.canvas.strokes) == 1
    app.canvas.undo(); assert app.canvas.empty()
    app.click("right"); assert app.page == "main"
    assert app.render().shape == (720, 1280, 3)


def test_objects_grab_and_drop():
    app = make_app(); app.goto("objects")
    o = app.objects[0]
    x, y = o["x"], o["y"]
    app.set_pointer((x, y)); app.click("left")
    assert app.grabbed is not None and app.grabbed["kind"] == "object"
    app.set_pointer((x + 100, y + 50))
    moved = app.objects[app.grabbed["i"]]
    assert moved is o and (moved["x"], moved["y"]) == (x + 100, y + 50)
    app.click("left"); assert app.grabbed is None


def test_remote_buttons():
    app = make_app()
    app.set_pointer((300, 300)); app.remote("next")                  # Next = left click on "Draw"
    assert app.page == "draw"
    app.remote("prev"); assert app.page == "main"                     # Previous = right click = back
    app.set_pointer(None); app.remote("next"); assert app.page == "main"   # no pointer, not PDF: nothing


def test_accuracy_check():
    app = make_app(); app._start_validate()
    for t in app.val["targets"]:
        app.set_pointer((t[0] + 3, t[1] + 4)); app.click("left")
    assert np.allclose(app.val["errs"], 5.0)
    app.render()


def test_calibration_pattern():
    import GUI
    app = make_app()
    img = app.calibration_pattern(1)                                   # corner 2 = top-right highlighted
    assert tuple(img[5, 1274]) == GUI.RED and tuple(img[5, 5]) != GUI.RED


def make_pdf(path):
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)                           # text page
    p.insert_text((72, 100), "Hello whiteboard world", fontsize=24)
    p.insert_text((72, 160), "second line of text", fontsize=24)
    p = doc.new_page(width=595, height=842)                           # "scanned" page: an image only
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 100), False)
    pix.clear_with(180)
    p.insert_image(pymupdf.Rect(72, 72, 472, 272), pixmap=pix)
    p = doc.new_page(width=842, height=595)                           # landscape text page
    p.insert_text((72, 100), "Third page", fontsize=30)
    doc.save(path); doc.close()


def test_pdf_page():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "lesson.pdf"); make_pdf(path)
        app = make_app()
        try: _pdf_checks(app, path)
        finally: app.close_pdf()


def _pdf_checks(app, path):
    if True:
        app.set_pointer((640, 300)); app.click("left")              # PDF card -> chooser (no document yet)
        assert app.page == "pdf_open"
        app.open_pdf(path)
        assert app.page == "pdf" and app.pdf.page_count == 3
        img, x0, y0, s = app._pdf_view()
        assert img.shape[0] <= 720 - TOP - 20 and img.shape[1] <= 1260 and y0 >= TOP

        # annotate page 1, change page, come back: annotation kept and on its own page only
        stroke(app, [(x0 + 50, y0 + 300), (x0 + 200, y0 + 330)])
        assert len(app._notes()["layer"].strokes) == 1
        app._pdf_step(1); assert app.pdf_page == 1 and not app._notes()["layer"].strokes
        app._pdf_step(-1); assert len(app._notes()["layer"].strokes) == 1

        # select tool: move the stroke
        app._pdf_set_tool("select")
        before = app._notes()["layer"].bbox(0)
        app.set_pointer((x0 + 125, y0 + 315)); app.click("left")
        assert app.grabbed["kind"] == "stroke"
        app.set_pointer((x0 + 225, y0 + 365)); app.click("left")
        after = app._notes()["layer"].bbox(0)
        assert np.allclose(np.subtract(after, before), (100, 50, 100, 50))

        # text tool: select "whiteboard world", lift it as a movable text element
        app._pdf_set_tool("text")
        words = app._word_boxes()
        assert [w[4] for w in words][:3] == ["Hello", "whiteboard", "world"]
        cen = lambda w: ((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)
        app.set_pointer(cen(words[1])); app.click("left")
        app.set_pointer(cen(words[2])); app.click("left")
        assert [w[4] for w in app._selected_words()] == ["whiteboard", "world"]
        labels = [b.label for b in app.buttons()]
        assert "Copy" in labels and "Lift text" in labels
        app.render()
        app._copy_selection(); assert app.requests[-1] == ("copy", "whiteboard world")
        app._lift_selection()
        assert app.grabbed["kind"] == "text" and app.pdf_tool == "select"
        app.set_pointer((600, 500)); app.click("left")              # drop it
        e = app._notes()["texts"][0]
        assert e["text"] == "whiteboard world" and (e["x"], e["y"]) == (612, 512)
        app.set_pointer((e["x"] + 5, e["y"] + 5)); app.click("left")  # grab it again and move
        app.set_pointer((300, 400)); app.click("left")
        assert text_box(e)[:2] == (295.0, 395.0)

        # scanned page: no text layer, nothing selectable
        app._pdf_step(1); app._pdf_set_tool("text")
        assert app.pdf.words(1) == [] and "scanned" in app.notice[0]
        app.set_pointer((640, 400)); app.click("left"); assert app.pdf_sel is None

        # remote: with no hand in view it turns pages; with the hand it clicks
        app.set_pointer(None)
        app.remote("next"); assert app.pdf_page == 2
        app.remote("next"); assert app.pdf_page == 2                  # last page: stays
        app.remote("prev"); app.remote("prev"); assert app.pdf_page == 0
        assert len(app._notes()["texts"]) == 1                        # nothing lost
        assert app.render().shape == (720, 1280, 3)

        # Home and back: document state kept
        app.home(); app.set_pointer((640, 300)); app.click("left")
        assert app.page == "pdf" and app.pdf_page == 0
        app.close_pdf()


def test_bad_pdf():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "broken.pdf")
        open(p, "w").write("not a pdf")
        app = make_app(); app.goto("pdf_open"); app.open_pdf(p)
        assert app.pdf is None and app.page == "pdf_open" and "Cannot open" in app.notice[0]


def test_rotated_pdf_word_boxes():
    """Word boxes must land on the rendered text also when a page is rotated."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rot.pdf")
        doc = pymupdf.open(); p = doc.new_page(width=595, height=842)
        p.insert_text((72, 100), "Rotated", fontsize=40); p.set_rotation(90); doc.save(path); doc.close()
        app = make_app(); app.open_pdf(path)
        img, x0, y0, s = app._pdf_view()
        (bx0, by0, bx1, by1, t), = app._word_boxes()
        dark = np.argwhere(img.min(axis=2) < 128)                    # rendered text pixels
        ty0, tx0 = dark.min(axis=0); ty1, tx1 = dark.max(axis=0)
        assert t == "Rotated"
        assert bx0 - 4 <= x0 + tx0 and x0 + tx1 <= bx1 + 4 and by0 - 4 <= y0 + ty0 and y0 + ty1 <= by1 + 4
        app.close_pdf()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print("ok  ", name)
        except Exception as e:
            failed += 1; print("FAIL", name, "->", type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
