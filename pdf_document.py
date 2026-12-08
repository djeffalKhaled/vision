# PDF support for the whiteboard (PyMuPDF): page rendering to NumPy images, word boxes for text
# selection, finding PDF files, and the two small desktop helpers (file dialog, clipboard).
#
# Text-based PDFs contain real text: every word comes with its box, so it can be selected.
# Scanned PDFs are only pictures of pages: words() is empty for them (no OCR), so they can be
# annotated and their annotations moved, but no text can be selected.
import glob
import os
from collections import OrderedDict

import numpy as np
import pymupdf

RENDER_CACHE = 3      # rendered pages kept in memory


class PdfDocument:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(path)
        self.doc = pymupdf.open(self.path)          # raises if the file is not a readable PDF
        if not self.doc.is_pdf or self.doc.page_count == 0:
            self.doc.close()
            raise ValueError(f"{self.name} is not a PDF with pages")
        self._renders = OrderedDict()               # (page, max_w, max_h) -> (BGR image, scale)
        self._words = {}

    @property
    def page_count(self):
        return self.doc.page_count

    def page_image(self, i, max_w, max_h):
        """Page i rendered to fit in max_w x max_h board pixels.
        Returns (BGR uint8 image, scale) where scale = image pixels per PDF point."""
        key = (i, int(max_w), int(max_h))
        if key in self._renders:
            self._renders.move_to_end(key)
            return self._renders[key]
        page = self.doc[i]
        r = page.rect
        s = min(max_w / r.width, max_h / r.height)  # rendered at display size: no wasted memory
        pix = page.get_pixmap(matrix=pymupdf.Matrix(s, s), alpha=False, colorspace=pymupdf.csRGB)
        rows = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)
        rgb = rows[:, :pix.width * 3].reshape(pix.height, pix.width, 3)
        img = np.ascontiguousarray(rgb[..., ::-1][:int(max_h), :int(max_w)])    # RGB -> BGR
        self._renders[key] = (img, s)
        if len(self._renders) > RENDER_CACHE:
            self._renders.popitem(last=False)
        return img, s

    def words(self, i):
        """Selectable words of page i in reading order: list of (x0, y0, x1, y1, text) in PDF points.
        Empty for a scanned page (an image has no text layer)."""
        if i not in self._words:
            page = self.doc[i]
            ws = page.get_text("words", sort=True)
            if page.rotation:                       # word boxes are in unrotated page space
                m = page.rotation_matrix
                ws = [tuple(pymupdf.Rect(w[:4]) * m) + (w[4],) for w in ws]
            self._words[i] = [tuple(w[:5]) for w in ws]
        return self._words[i]

    def close(self):
        self.doc.close()


def list_pdfs(dirs, limit=8):
    """Most recently modified PDF files found directly in the given folders."""
    found = {}
    for d in dirs:
        for p in glob.glob(os.path.join(os.path.expanduser(d), "*.pdf")):
            found[os.path.abspath(p)] = os.path.getmtime(p)
    return sorted(found, key=found.get, reverse=True)[:limit]


def browse_for_pdf(initial_dir=None):
    """Native 'Open file' dialog. Returns the chosen path or None (blocks until closed)."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)               # above the full-screen board window
    try:
        path = filedialog.askopenfilename(parent=root, title="Open a PDF",
                                          initialdir=os.path.expanduser(initial_dir or "~"),
                                          filetypes=[("PDF documents", "*.pdf"), ("All files", "*.*")])
    finally:
        root.destroy()
    return path or None


def copy_to_clipboard(text):
    """Put text on the system clipboard."""
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.clipboard_clear()
    root.clipboard_append(text)
    root.update()                                   # hand the text over before the window goes away
    root.destroy()
