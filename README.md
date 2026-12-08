# Smart Interactive Whiteboard
Whiteboards are simple and widely used. However, they do not have the ability to interact with computers as information written on them remains static. Within this project we aimed to make a standard whiteboard interactive, using only a projector, a camera and computer vision. The projector projects an application onto the whiteboard and the camera tracks a users pointer allowing interaction to occur on the whiteboard.

## Features
- **Calibration:** the board shows a target on the 4 corners of the application image; click them in the camera
  view in the order shown (1 top-left, 2 top-right, 3 bottom-right, 4 bottom-left). A homography
  (DLT + Hartley normalisation + SVD) maps camera pixels to application pixels. Because the corners are those of
  the projected application window, what is shown and where you point are aligned, whatever the camera position.
- **Index-finger tracking:** MediaPipe Hands, landmark 8 (`hand_tracking.py`), smoothed by `PointerFilter`.
- **Mouse input:** left and right clicks act at the current hand-tracked pointer on the board. Left click
  selects controls or starts drawing/grabbing; right click lifts the pen, drops an item, or goes back.
- **Interface** (`GUI.py`): Draw, PDF, Objects, Settings, Quit.
- **PDF page** (`pdf_document.py`, PyMuPDF): open a PDF (recent files from `pdfs/`, Documents, Downloads,
  Desktop, or *Browse...*), turn pages, annotate (pen / eraser / colours / undo / clear), select and move
  annotations, select real PDF text (2 clicks: first and last word), copy it or lift it into a movable text box.
  Annotations are kept per page in memory; the PDF file itself is never modified.
- **Accuracy test:** Settings > Check accuracy reports mean, RMS and max error.

## Requirements
- Python 3.9 - 3.12 (MediaPipe)
- Webcam or phone camera (DroidCam) and a projector

```bash
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Usage
```bash
.venv\Scripts\python main.py
```
1. The board window opens full screen (`f` toggles). With a projector as a 2nd screen, set `window_pos`
   in `config.json` (e.g. `[1920, 0]`) so the window opens on it.
2. Press `c` (or Settings > Calibrate camera) and click the 4 highlighted corners in the camera window, then Enter.
   Redo it whenever the camera, projector or board moves.
3. Point with the index finger, then use the mouse's left/right buttons to click at that tracked position.
   The physical mouse cursor position is ignored. Set `flip_x` to `true` in `config.json` if horizontal
   hand movement is reversed.
4. Keys: `c` calibrate, `d` camera view, `f` full screen, `q`/`Esc` quit.

Tests (no camera needed): `.venv\Scripts\python tests/test_core.py`

## Limitations
- Calibration must be redone if the camera, projector or board moves (old `calibration.json` files made before
  the corner-order change are ignored).
- Scanned PDFs are images: they can be annotated, but their text cannot be selected (no OCR).
- Lifted PDF text is shown with the OpenCV font: accents are removed in the text box (the copied text keeps them).
- PDF annotations live in memory: they are lost when the application closes or the PDF is closed.

## Group 
- BENTELIDJAN Souheil
- DJEFFAL Khaled Faiz
- HADJ AMEUR Ahmed
- KAMELI Moncef
- MIRI Mohamad Weeam