"""Whiteboard UI state machine: set_pointer(pos | None) + click('left' | 'right') in, render() -> BGR image out.
LEFT click: press the button under the pointer / pen down<->up on a canvas / grab<->drop an element.
RIGHT click: pen up if drawing, drop if dragging, otherwise back one level.
The presenter remote's two buttons arrive through remote('next' | 'prev'), see App.remote.
Pages: main -> draw | pdf (pdf_open) | objects | settings -> validate | quit"""
import os
import textwrap
import time
import unicodedata
from collections import namedtuple
from functools import partial
import numpy as np
from graphics import (rgb, fill_rect, blend_rect, rect_outline, fill_circle, circle_outline, draw_line, put_text,
                      text_size)
from calibration import CORNER_NAMES
from pdf_document import PdfDocument, list_pdfs

# ---- constants (colours are BGR) ---------------------------------------------------------------
BG, INK, GREY, RED = (252, 252, 250), (40, 40, 40), (140, 140, 140), rgb(200, 30, 30)
C_BAR, C_BTN, C_ACC = rgb(235, 238, 245), rgb(60, 90, 170), rgb(20, 70, 160)
CARD_COLORS = [rgb(40, 90, 170), rgb(200, 90, 30), rgb(150, 50, 140), rgb(30, 130, 150), rgb(90, 90, 110), rgb(170, 40, 40)]
PEN_COLORS = [("Black", rgb(25, 25, 25)), ("Red", rgb(220, 30, 30)), ("Blue", rgb(30, 60, 220)), ("Orange", rgb(240, 130, 0))]
PEN_THICK, ERASER_SIZE, TOP = [("Thin", 3), ("Medium", 8), ("Thick", 16)], 40, 80
PDF_TOOLS = ("pen", "eraser", "select", "text")
HIGHLIGHT = rgb(255, 225, 60)
OBJECTS = [dict(kind="square", x=250, y=330, s=90, c=rgb(40, 90, 170)), dict(kind="circle", x=620, y=380, s=55, c=rgb(220, 120, 20)),
           dict(kind="bar", x=980, y=330, s=120, c=rgb(150, 50, 140))]
HALF = {"square": (1.0, 1.0), "bar": (2.2, 0.35)}      # half width / height of an object, in units of its size "s"
put_center = partial(put_text, center=True)


def ascii_text(t):
    """The OpenCV font only has ASCII: drop accents (e -> e) and replace other symbols."""
    t = unicodedata.normalize("NFKD", t.translate(str.maketrans("‘’“”–—…", "''\"\"--.")))
    return "".join(c for c in t if not unicodedata.combining(c)).encode("ascii", "replace").decode()


def text_element(text, x, y, scale):
    """An application-created text box (e.g. text lifted from a PDF): wrapped lines + position."""
    lines = textwrap.wrap(ascii_text(" ".join(text.split())), 48)[:12] or [""]
    return dict(text=text, lines=lines, x=float(x), y=float(y), scale=scale)


def text_box(e):
    """(x0, y0, x1, y1, line height) of a text element on the board."""
    lh = int(text_size("Ag", e["scale"], 2)[1] * 1.9) + 4
    w = max(text_size(l, e["scale"], 2)[0] for l in e["lines"]) + 16
    return e["x"], e["y"], e["x"] + w, e["y"] + lh * len(e["lines"]) + 8, lh


def clamp(v, lo, hi): return min(max(v, lo), hi)


def grid_rects(cols, rows, x0, y0, x1, y1, gap=24):
    """Row-major (x0, y0, x1, y1) cells filling the area."""
    w, h = (x1 - x0 - gap * (cols - 1)) / cols, (y1 - y0 - gap * (rows - 1)) / rows
    return [tuple(int(v) for v in (x0 + c * (w + gap), y0 + r * (h + gap), x0 + c * (w + gap) + w, y0 + r * (h + gap) + h))
            for r in range(rows) for c in range(cols)]


def hit_box(b, p, margin=0):
    return b[0] - margin <= p[0] <= b[2] + margin and b[1] - margin <= p[1] <= b[3] + margin


def hit_object(o, p):
    if o["kind"] == "circle": return np.hypot(p[0] - o["x"], p[1] - o["y"]) <= o["s"]
    kw, kh = HALF[o["kind"]]
    return abs(p[0] - o["x"]) <= kw * o["s"] and abs(p[1] - o["y"]) <= kh * o["s"]


class Btn(namedtuple("Btn", "rect label fn selected color swatch", defaults=(False, C_BTN, None))):
    def contains(self, p): return self.rect[0] <= p[0] < self.rect[2] and self.rect[1] <= p[1] < self.rect[3]


class DrawingLayer:
    """Transparent drawing surface (RGB + mask). Strokes keep their segments so undo can redraw."""
    def __init__(self, w, h):
        self.rgb, self.mask = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool)
        self.strokes, self.last = [], None             # stroke = ((color, thick, erase), [(prev_point | None, point), ...])

    def begin(self, color, thick, erase): self.strokes.append(((color, thick, erase), [])); self.last = None
    def break_(self): self.last = None
    def composite(self, img): img[self.mask] = self.rgb[self.mask]
    def empty(self): return not self.mask.any()
    def undo(self): self.strokes[-1:] = []; self._redraw()          # drops the last stroke, if any
    def clear(self): self.strokes.clear(); self._redraw()

    def add_point(self, p):
        p = (float(p[0]), float(p[1]))
        self.strokes[-1][1].append((self.last, p)); self._draw(self.strokes[-1][0], self.last, p); self.last = p

    def hit(self, p, tol=12):
        """Index of the top-most pen stroke passing within tol px of p, or None (eraser strokes are not selectable)."""
        for i in reversed(range(len(self.strokes))):
            (_, thick, erase), segs = self.strokes[i]
            if erase or not segs: continue
            b = np.array([q for _, q in segs], float)                # segment ends; a dot has a == b
            a = np.array([q if q is not None else e for (q, _), e in zip(segs, b)], float)
            ab, ap = b - a, np.asarray(p, float) - a
            t = np.clip((ab * ap).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
            d = np.hypot(*(ap - t[:, None] * ab).T)                  # distance from p to each segment
            if (d <= tol + thick / 2).any(): return i

    def bbox(self, i):
        (_, thick, _), segs = self.strokes[i]
        pts = np.array([b for _, b in segs])
        r = thick / 2 + 6
        return pts[:, 0].min() - r, pts[:, 1].min() - r, pts[:, 0].max() + r, pts[:, 1].max() + r

    def move(self, i, dx, dy):
        """Translate stroke i (a selected annotation) and redraw the layer."""
        shift = lambda q: None if q is None else (q[0] + dx, q[1] + dy)
        style, segs = self.strokes[i]
        self.strokes[i] = (style, [(shift(a), shift(b)) for a, b in segs]); self._redraw()

    def _draw(self, style, a, b):
        color, thick, erase = style
        draw_line(self.rgb, b if a is None else a, b, color, thick, self.mask, erase)

    def _redraw(self):
        self.last, self.rgb[:], self.mask[:] = None, 0, False
        for style, segs in self.strokes:
            for a, b in segs: self._draw(style, a, b)


class App:
    def __init__(self, cfg):
        self.cfg, self.W, self.H = cfg, cfg.board_w, cfg.board_h
        self.flags = {"show_pointer": True, "show_status": True, "debug": False}
        self.requests = []  # requests: 'calibrate' | 'quit' | 'debug' | 'browse_pdf' | ('copy', text)
        self.pointer, self.pointer_fresh, self.flash, self.last_event = None, False, None, "-"
        self.notice, self.pdf, self.pdf_files = None, None, []
        self.reset()

    # ---- state & navigation ------------------------------------------------------------------
    def _set(self, **attrs): self.__dict__.update(attrs)

    def reset(self):
        self._set(page="main", history=[], canvas=DrawingLayer(self.W, self.H),
                  pen_color=0, pen_thick=1, eraser=False, pen_down=False, val=None, grabbed=None)
        self._reset_objects()
        self.close_pdf()

    def _reset_objects(self): self._set(objects=[dict(o) for o in OBJECTS], grabbed=None)
    def _go(self, page, history):
        self._lift_pen(); self._set(grabbed=None, page=page, history=history)
        if page == "pdf_open": self.pdf_files = list_pdfs(self.cfg.pdf_dirs)       # scanned once per visit
    def goto(self, page): self._go(page, self.history + [self.page])
    def back(self): self._go(self.history[-1] if self.history else self.page, self.history[:-1])
    def home(self): self._go("main", [])

    def _lift_pen(self):
        self.pen_down = False
        if (layer := self.active_layer()) is not None: layer.break_()

    def active_layer(self):
        """Drawing layer currently receiving pen strokes, or None."""
        if self.page == "draw": return self.canvas
        if self.page == "pdf" and self.pdf is not None and self.pdf_tool in ("pen", "eraser"): return self._notes()["layer"]

    def _pen_style(self):
        erase = self.pdf_tool == "eraser" if self.page == "pdf" else self.eraser
        return PEN_COLORS[self.pen_color][1], ERASER_SIZE if erase else PEN_THICK[self.pen_thick][1], erase

    def show_notice(self, text, seconds=2.5): self.notice = (text, time.time() + seconds)

    def _layer_op(self, op):
        layer = self._notes()["layer"] if self.page == "pdf" and self.pdf is not None else self.active_layer()
        if layer is not None: getattr(layer, op)()
        if op == "clear" and self.page == "pdf" and self.pdf is not None: self._notes()["texts"].clear()

    # ---- presenter remote ----------------------------------------------------------------------
    def remote(self, button):
        """A press on the presenter remote: 'next' or 'prev' (its two buttons arrive as mouse buttons).
        With the hand pointer on the board, Next acts as a LEFT click (press / pen / grab) and Previous as a
        RIGHT click (pen up / drop / back).  On a PDF page with no hand in view they turn the pages,
        like a slideshow remote, so drawing / selecting never changes page by accident."""
        if self.pointer is None and self.page == "pdf" and self.pdf is not None:
            self._pdf_step(1 if button == "next" else -1)
        else:
            self.click("left" if button == "next" else "right")

    # ---- inputs --------------------------------------------------------------------------------
    def set_pointer(self, pos, fresh=True):
        """pos: (x, y) in board pixels, or None when the pointer is lost."""
        p = self.pointer = None if pos is None else (float(pos[0]), float(pos[1]))
        self.pointer_fresh, layer, g = fresh, self.active_layer(), self.grabbed
        if self.pen_down and layer is not None:
            if p is not None and p[1] > TOP: layer.add_point(p)
            else: layer.break_()
        if g is None or p is None: return
        x, y = clamp(p[0] + g["dx"], 0, self.W), clamp(p[1] + g["dy"], TOP, self.H)
        if g["kind"] == "object": self.objects[g["i"]].update(x=x, y=y)
        elif g["kind"] == "text": self._notes()["texts"][g["i"]].update(x=x, y=y)
        elif g["kind"] == "stroke":                                 # strokes store their points: move by the delta
            self._notes()["layer"].move(g["i"], x - g["x"], y - g["y"]); g.update(x=x, y=y)

    def click(self, kind):
        self.last_event, p = kind, self.pointer
        if p is None: return
        self.flash = (p[0], p[1], kind, time.time())
        if kind == "right":                                         # pen up / drop / back
            if self.pen_down: self._lift_pen()
            elif self.grabbed is not None: self.grabbed = None
            elif self.page == "pdf" and self.pdf_sel is not None: self.pdf_sel = None
            elif self.page != "main": self.back()
        elif hit := next((b for b in self.buttons() if b.contains(p)), None): hit.fn()
        elif p[1] > TOP: self._canvas_click(p)

    def _canvas_click(self, p):
        layer, pg, v = self.active_layer(), self.page, self.val
        if self.grabbed is not None: self.grabbed = None            # any click on the canvas drops what is held
        elif layer is not None:                                     # draw / annotate: pen down <-> up
            if self.pen_down: return self._lift_pen()
            self.pen_down = True
            layer.begin(*self._pen_style())
            layer.add_point(p)
        elif pg == "objects":                                       # grab the top-most object under the pointer
            i = next((i for i in reversed(range(len(self.objects))) if hit_object(self.objects[i], p)), None)
            if i is not None:
                o = self.objects.pop(i); self.objects.append(o)     # bring to front
                self.grabbed = {"kind": "object", "i": len(self.objects) - 1, "dx": o["x"] - p[0], "dy": o["y"] - p[1]}
        elif pg == "pdf" and self.pdf is not None:
            if self.pdf_tool == "select": self._pdf_grab(p)
            elif self.pdf_tool == "text": self._pdf_text_click(p)
        elif pg == "validate" and v is not None and v["idx"] < len(v["targets"]):
            t = v["targets"][v["idx"]]
            v["errs"].append(float(np.hypot(p[0] - t[0], p[1] - t[1]))); v["idx"] += 1

    def _toggle(self, key):
        self.flags[key] = not self.flags[key]
        if key == "debug": self.requests.append("debug")

    # ---- PDF page --------------------------------------------------------------------------------
    def open_pdf(self, path):
        try: doc = PdfDocument(path)
        except Exception as e: return self.show_notice(f"Cannot open {os.path.basename(path)}: {e}", 4)
        self.close_pdf()
        self._set(pdf=doc, pdf_page=0, pdf_notes={})
        if self.page == "pdf_open": self.back()                     # back to the PDF page (or the menu)
        if self.page != "pdf": self.goto("pdf")

    def close_pdf(self):
        if self.pdf is not None: self.pdf.close()
        self._set(pdf=None, pdf_page=0, pdf_notes={}, pdf_tool="pen", pdf_sel=None)

    def _open_pdf_page(self):
        self.goto("pdf" if self.pdf is not None else "pdf_open")

    def _notes(self):
        """Annotations of the current PDF page: drawing layer + text elements (the PDF file is never changed)."""
        if self.pdf_page not in self.pdf_notes:
            self.pdf_notes[self.pdf_page] = {"layer": DrawingLayer(self.W, self.H), "texts": []}
        return self.pdf_notes[self.pdf_page]

    def _pdf_step(self, d):
        n = clamp(self.pdf_page + d, 0, self.pdf.page_count - 1)
        if n != self.pdf_page:
            self._lift_pen(); self._set(grabbed=None, pdf_sel=None, pdf_page=n)

    def _pdf_set_tool(self, t):
        self._lift_pen(); self._set(pdf_tool=t, grabbed=None, pdf_sel=None)
        if t == "text" and not self.pdf.words(self.pdf_page):
            self.show_notice("No selectable text on this page (scanned image: no text layer)", 3)

    def _pdf_view(self):
        """Current page image and its placement: (img, x0, y0, scale) with board = (x0, y0) + scale * PDF point."""
        aw, ah = self.W - 20, self.H - TOP - 20
        img, s = self.pdf.page_image(self.pdf_page, aw, ah)
        return img, 10 + (aw - img.shape[1]) // 2, TOP + 10 + (ah - img.shape[0]) // 2, s

    def _word_boxes(self):
        _, x0, y0, s = self._pdf_view()
        return [(x0 + a * s, y0 + b * s, x0 + c * s, y0 + d * s, t) for a, b, c, d, t in self.pdf.words(self.pdf_page)]

    def _pdf_grab(self, p):
        """Select tool: grab the top-most text element, else the stroke, under the pointer."""
        notes = self._notes()
        i = next((i for i in reversed(range(len(notes["texts"]))) if hit_box(text_box(notes["texts"][i]), p)), None)
        if i is not None:
            e = notes["texts"][i]
            self.grabbed = {"kind": "text", "i": i, "dx": e["x"] - p[0], "dy": e["y"] - p[1]}
        elif (i := notes["layer"].hit(p)) is not None:
            self.grabbed = {"kind": "stroke", "i": i, "dx": 0.0, "dy": 0.0, "x": p[0], "y": p[1]}

    def _pdf_text_click(self, p):
        """Text tool: 1st click on a word starts a selection, 2nd click on a word ends it; elsewhere = clear."""
        boxes = self._word_boxes()
        if not boxes: return self.show_notice("No selectable text on this page (scanned image: no text layer)", 3)
        i = next((i for i, b in enumerate(boxes) if hit_box(b, p, 3)), None)
        if i is None: self.pdf_sel = None
        elif self.pdf_sel is not None and self.pdf_sel[2]: self.pdf_sel = [self.pdf_sel[0], i, False]
        else: self.pdf_sel = [i, i, True]                         # open: the next word click ends it

    def _selected_words(self):
        if self.pdf_sel is None: return []
        a, b = sorted(self.pdf_sel[:2])
        return self._word_boxes()[a:b + 1]

    def _copy_selection(self):
        self.requests.append(("copy", " ".join(w[4] for w in self._selected_words())))
        self.show_notice("Text copied to the clipboard")

    def _lift_selection(self):
        """Copy the selected PDF text into a movable text element held by the pointer (drop it with a click)."""
        words = self._selected_words()
        if not words: return
        h = min(w[3] - w[1] for w in words)
        notes = self._notes()
        notes["texts"].append(text_element(" ".join(w[4] for w in words), words[0][0], words[0][1], clamp(h / 30, 0.45, 1.1)))
        self._set(pdf_sel=None, pdf_tool="select",
                  grabbed={"kind": "text", "i": len(notes["texts"]) - 1, "dx": 12.0, "dy": 12.0})

    def _start_validate(self, goto_page=True):
        fr = (0.1, 0.5, 0.9)                                        # targets stay below the toolbar: a click never hits a button
        self.val = {"targets": [(self.W * fx, TOP + (self.H - TOP) * fy) for fy in fr for fx in fr], "idx": 0, "errs": []}
        if goto_page: self.goto("validate")

    # ---- buttons per page ----------------------------------------------------------------------
    def _bar(self, *items):
        """Toolbar from (label, fn[, Btn kwargs]) items; a Home button always comes first."""
        items = [("Home", self.home), *items]
        rects = grid_rects(len(items), 1, 10, 10, self.W - 10, TOP - 10, 8)
        return [Btn(r, lab, fn, **(kw[0] if kw else {})) for r, (lab, fn, *kw) in zip(rects, items)]

    def _cards(self, items, cols, x0, x1):                          # big coloured menu buttons on a grid
        rects = grid_rects(cols, 2, x0, 190, x1, self.H - 60)
        return [Btn(r, lab, fn, color=CARD_COLORS[i % 6]) for i, (r, (lab, fn)) in enumerate(zip(rects, items))]

    def buttons(self):
        pg, f, v, W = self.page, self.flags, self.val, self.W
        uc = [("Undo", partial(self._layer_op, "undo")), ("Clear", partial(self._layer_op, "clear"))]
        if pg == "main":
            pages = [("Draw", partial(self.goto, "draw")), ("PDF", self._open_pdf_page), ("Objects", partial(self.goto, "objects")),
                     ("Settings", partial(self.goto, "settings"))]
            return self._cards(pages + [("Quit", partial(self.requests.append, "quit"))], 3, 80, W - 80)
        if pg == "draw":
            pen = not self.eraser
            return self._bar(*[("", partial(self._set, pen_color=i, eraser=False), {"swatch": c, "selected": self.pen_color == i and pen})
                               for i, (_, c) in enumerate(PEN_COLORS)],
                             *[(n, partial(self._set, pen_thick=i, eraser=False), {"selected": self.pen_thick == i and pen})
                               for i, (n, _) in enumerate(PEN_THICK)],
                             ("Eraser", lambda: self._set(eraser=not self.eraser), {"selected": self.eraser}), *uc)
        if pg == "pdf" and self.pdf is not None:
            tools = [(t.capitalize(), partial(self._pdf_set_tool, t), {"selected": self.pdf_tool == t}) for t in PDF_TOOLS]
            edit = ([("Copy", self._copy_selection), ("Lift text", self._lift_selection)] if self.pdf_sel is not None and not self.pdf_sel[2]
                    else uc)
            return self._bar(("Open", partial(self.goto, "pdf_open")), ("< Prev", partial(self._pdf_step, -1)),
                             ("Next >", partial(self._pdf_step, 1)), *tools,
                             ("Color", lambda: self._set(pen_color=(self.pen_color + 1) % len(PEN_COLORS)),
                              {"color": PEN_COLORS[self.pen_color][1]}), *edit)
        if pg == "pdf_open":
            rects = grid_rects(4, 2, 50, 190, W - 50, self.H - 60)
            return self._bar(("Browse...", partial(self.requests.append, "browse_pdf"))) + [
                Btn(r, ascii_text(os.path.splitext(os.path.basename(f))[0]), partial(self.open_pdf, f), color=CARD_COLORS[i % 6])
                for i, (r, f) in enumerate(zip(rects, self.pdf_files))]
        if pg == "objects": return self._bar(("Reset objects", self._reset_objects))
        if pg == "settings":
            toggles = [(f"{n}: {'ON' if f[k] else 'OFF'}", partial(self._toggle, k))
                       for n, k in (("Pointer", "show_pointer"), ("Status bar", "show_status"), ("Camera view", "debug"))]
            items = [*toggles,
                     ("Calibrate camera", partial(self.requests.append, "calibrate")),
                     ("Check accuracy", self._start_validate), ("Reset application", self.reset)]
            return self._bar() + self._cards(items, 4, 50, W - 50)
        if pg == "validate" and v is not None and v["idx"] >= len(v["targets"]):
            return self._bar(("Retry", partial(self._start_validate, goto_page=False)))
        return self._bar()

    # ---- rendering -----------------------------------------------------------------------------
    def _draw_button(self, img, b):
        x0, y0, x1, y1 = b.rect
        w, h, cx, cy = x1 - x0, y1 - y0, (x0 + x1) // 2, (y0 + y1) // 2
        col = np.array(b.color, float)
        if self.pointer is not None and b.contains(self.pointer): col = col * 0.75 + 255 * 0.25     # hover: lighten
        fill_rect(img, x0, y0, x1, y1, col.astype(np.uint8))
        if b.swatch is not None: fill_circle(img, cx, cy, 18, b.swatch)
        else:
            big = h > 150
            scale, thick = (1.4, 3) if big else (0.7, 2)
            scale *= min(1.0, (w - 14) / max(text_size(b.label, scale, thick)[0], 1))                # shrink long labels
            put_center(img, b.label, cx, cy + int(10 * scale + (8 if big else 0)), scale, (255, 255, 255), thick)
        if b.selected: rect_outline(img, x0, y0, x1, y1, (0, 0, 0), 4)

    def render(self):
        W, H, pg = self.W, self.H, self.page
        img = np.empty((H, W, 3), np.uint8)
        img[:] = BG
        if pg != "main": fill_rect(img, 0, 0, W, TOP, C_BAR)
        if pg == "main":                                            # page content, under the drawing layers
            put_center(img, "Computer Vision Project", W // 2, 100, 1.6, C_ACC, 4)
        elif pg == "draw":
            rect_outline(img, 0, TOP, W, H, (200, 200, 200), 3)
        elif pg == "objects":
            g = self.grabbed
            for i, o in enumerate(self.objects): self._draw_object(img, o, g is not None and g["i"] == i)
        elif pg == "pdf" and self.pdf is not None: self._draw_pdf(img)
        elif pg == "pdf_open":
            put_center(img, "Choose a PDF", W // 2, 150, 1.2, C_ACC, 3)
            if not self.pdf_files:
                put_center(img, "No PDF in " + ", ".join(self.cfg.pdf_dirs) + "  -  use Browse...", W // 2, 330, 0.7, GREY, 2)
        elif pg == "validate": self._draw_validate(img)
        elif pg == "settings": put_center(img, "Settings", W // 2, 150, 1.2, C_ACC, 3)
        if pg == "draw": self.canvas.composite(img)                 # drawing layer, then buttons / status / pointer on top
        for b in self.buttons(): self._draw_button(img, b)
        if self.flags["show_status"]: self._draw_status(img)
        self._draw_notice(img)
        self._draw_pointer(img)
        return img

    def calibration_pattern(self, current):
        """Board image shown while calibrating: the 4 corners of the application image, corner `current` highlighted.
        The user clicks these corners in the camera view, so the board coordinates match the projected window exactly."""
        W, H = self.W, self.H
        img = np.full((H, W, 3), 255, np.uint8)
        rect_outline(img, 0, 0, W, H, (0, 0, 0), 6)
        for k, (cx, cy) in enumerate(((0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1))):
            col = RED if k == current else (150, 150, 150) if k < current else (215, 215, 215)
            fill_circle(img, cx, cy, 80 if k == current else 50, col)
            put_text(img, str(k + 1), 100 if cx == 0 else W - 135, 130 if cy == 0 else H - 100, 1.8, col, 4)
        put_center(img, "CALIBRATION", W // 2, H // 2 - 40, 1.4, C_ACC, 3)
        msg = (f"In the camera window, click corner {current + 1}: the {CORNER_NAMES[current]} red disc" if current < 4
               else "Press Enter in the camera window to accept")
        put_center(img, msg, W // 2, H // 2 + 20, 0.8, INK, 2)
        return img

    def _draw_pdf(self, img):
        page, x0, y0, s = self._pdf_view()
        h, w = page.shape[:2]
        fill_rect(img, x0 + 5, y0 + 5, x0 + w + 5, y0 + h + 5, (205, 205, 205))           # shadow
        img[y0:y0 + h, x0:x0 + w] = page
        for b in self._selected_words(): blend_rect(img, b[0], b[1], b[2], b[3], HIGHLIGHT, 0.45)
        notes, g = self._notes(), self.grabbed
        notes["layer"].composite(img)
        for i, e in enumerate(notes["texts"]): self._draw_text_element(img, e, g is not None and g["kind"] == "text" and g["i"] == i)
        if g is not None and g["kind"] == "stroke": rect_outline(img, *notes["layer"].bbox(g["i"]), (0, 0, 0), 2)
        label = f"{ascii_text(self.pdf.name)}  -  page {self.pdf_page + 1}/{self.pdf.page_count}  -  {self.pdf_tool}"
        if self.pdf_sel is not None and self.pdf_sel[2]: label += ": click the last word"
        lx = self.W - text_size(label, 0.55, 1)[0] - 24
        blend_rect(img, lx, self.H - 26, self.W, self.H, (255, 255, 255), 0.8)
        put_text(img, label, lx + 12, self.H - 8, 0.55, (60, 60, 60), 1)

    def _draw_text_element(self, img, e, held):
        x0, y0, x1, y1, lh = text_box(e)
        blend_rect(img, x0, y0, x1, y1, (210, 250, 255), 0.85)
        rect_outline(img, x0, y0, x1, y1, (0, 0, 0) if held else GREY, 3 if held else 1)
        thick = 1 if e["scale"] < 0.7 else 2
        for k, line in enumerate(e["lines"]): put_text(img, line, x0 + 8, y0 + 4 + lh * (k + 1) - lh // 4, e["scale"], INK, thick)

    def _draw_notice(self, img):
        if self.notice is None: return
        text, t_end = self.notice
        if time.time() > t_end: self.notice = None; return
        w = text_size(text, 0.7, 2)[0] + 40
        blend_rect(img, (self.W - w) // 2, self.H - 90, (self.W + w) // 2, self.H - 45, (40, 40, 40), 0.85)
        put_center(img, text, self.W // 2, self.H - 60, 0.7, (255, 255, 255), 2)

    def _draw_object(self, img, o, grabbed):
        x, y, s = int(o["x"]), int(o["y"]), int(o["s"])
        if o["kind"] == "circle": fill_circle(img, x, y, s, o["c"])
        else:
            w, h = (int(k * s) for k in HALF[o["kind"]])
            fill_rect(img, x - w, y - h, x + w, y + h, o["c"])
        if grabbed: circle_outline(img, x, y, s + 14, (0, 0, 0), 3)

    def _draw_validate(self, img):
        if (v := self.val) is None: return
        n, i = len(v["targets"]), v["idx"]
        if i < n:
            for x, y in v["targets"][:i]: fill_circle(img, x, y, 6, (150, 200, 150))                 # already measured
            x, y = v["targets"][i]                                                                   # current target: red cross
            circle_outline(img, x, y, 26, RED, 4)
            draw_line(img, (x - 40, y), (x + 40, y), RED, 2); draw_line(img, (x, y - 40), (x, y + 40), RED, 2)
            put_center(img, f"Target {i + 1}/{n}: point your index finger at the red cross, then press NEXT", self.W // 2, TOP + 40, 0.75, INK, 2)
        else:
            e = np.array(v["errs"])
            put_center(img, "Accuracy of the calibration", self.W // 2, 220, 1.2, C_ACC, 3)
            for k, t in enumerate([f"mean error : {e.mean():6.1f} board px  ({100 * e.mean() / self.W:.2f}% of board width)",
                                   f"RMS error  : {np.sqrt((e ** 2).mean()):6.1f} board px", f"max error  : {e.max():6.1f} board px"]):
                put_text(img, t, 300, 320 + 60 * k, 0.95, INK, 2)

    def _draw_status(self, img):
        p = self.pointer
        ptxt = "pointer: lost" if p is None else f"pointer: ({p[0]:.0f}, {p[1]:.0f})"
        txt = f"{self.page} | {ptxt} | last click: {self.last_event}" + ("  | PEN DOWN" if self.pen_down else "")
        blend_rect(img, 0, self.H - 26, 560, self.H, (255, 255, 255), 0.7)
        put_text(img, txt, 8, self.H - 8, 0.5, (60, 60, 60), 1)

    def _draw_pointer(self, img):
        if self.flash is not None:                                  # click ripple
            fx, fy, kind, t0 = self.flash
            dt = time.time() - t0
            if dt < 0.35: circle_outline(img, fx, fy, 18 + int(60 * dt), rgb(240, 130, 0) if kind == "left" else RED, 5)   # never green
            else: self.flash = None
        if not self.flags["show_pointer"] or self.pointer is None: return
        x, y = self.pointer
        col = rgb(210, 30, 30) if self.pen_down else rgb(20, 70, 200)
        if not self.pointer_fresh: col = (150, 150, 150)
        circle_outline(img, x, y, 16, (255, 255, 255), 6); circle_outline(img, x, y, 16, col, 3); fill_circle(img, x, y, 4, col)
