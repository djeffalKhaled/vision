# make_figures.py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from types import SimpleNamespace
from marker_tracking import MarkerDetector

IMG = r"frame1.jpg"
frame = cv2.imread(IMG)
if frame is None:
    raise SystemExit("Could not read the image - check the path")

# click on the colored part (the color of tracking)
scale = min(1.0, 900 / frame.shape[0])
view = cv2.resize(frame, None, fx=scale, fy=scale)
click = {}

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        click["pt"] = (int(x / scale), int(y / scale))

cv2.namedWindow("Click on the marker, then press any key")
cv2.setMouseCallback("Click on the marker, then press any key", on_mouse)
cv2.imshow("Click on the marker, then press any key", view)
cv2.waitKey(0)
cv2.destroyAllWindows()
if "pt" not in click:
    raise SystemExit("You didn't click on the image")

# thresholding
x, y = click["pt"]
hsv_full = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV_FULL)
patch = hsv_full[max(0, y - 6):y + 6, max(0, x - 6):x + 6].reshape(-1, 3)
H, S, V = np.median(patch, axis=0)
H, S, V = H * 360 / 255, S / 255, V / 255
print(f"Sampled  H={H:.0f} deg  S={S:.2f}  V={V:.2f}")

cfg = SimpleNamespace(
    detect_stride=2,
    h_min=(H - 30) % 360,
    h_max=(H + 30) % 360,
    s_min=max(0.10, S - 0.25),
    v_min=max(0.08, V - 0.20),
    min_area=15,
)
print(vars(cfg))

# marker detection
det = MarkerDetector(cfg)

st = cfg.detect_stride
hsv = cv2.cvtColor(frame[::st, ::st], cv2.COLOR_BGR2HSV_FULL)
h_min = (cfg.h_min % 360) * 255 / 360
h_max = (cfg.h_max % 360) * 255 / 360
lo_s, lo_v = cfg.s_min * 255, cfg.v_min * 255
if h_min <= h_max:
    raw_mask = cv2.inRange(hsv, (h_min, lo_s, lo_v), (h_max, 255, 255))
else:
    raw_mask = (cv2.inRange(hsv, (h_min, lo_s, lo_v), (255, 255, 255)) |
                cv2.inRange(hsv, (0, lo_s, lo_v), (h_max, 255, 255)))

pos = det.detect(frame)
opened = det.last_mask
print("Detected position:", pos)

result = frame.copy()
if pos is not None:
    p = (int(pos[0]), int(pos[1]))
    cv2.circle(result, p, 30, (0, 0, 255), 5)
    cv2.drawMarker(result, p, (0, 0, 255), cv2.MARKER_CROSS, 50, 5)
else:
    print("WARNING: nothing detected - try a brighter photo or click elsewhere")

# figure plots
panels = [("(a) Original frame", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), None),
          ("(b) HSV conversion", hsv, None),
          ("(c) Mask after inRange", raw_mask, "gray"),
          ("(d) After MORPH_OPEN", opened, "gray"),
          ("(e) Detected centre", cv2.cvtColor(result, cv2.COLOR_BGR2RGB), None)]

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, (title, im, cmap) in zip(axes, panels):
    ax.imshow(im, cmap=cmap)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.savefig("fig_colour_pipeline.png", dpi=200)
print("Saved fig_colour_pipeline.png")