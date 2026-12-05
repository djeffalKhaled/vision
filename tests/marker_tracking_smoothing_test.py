# make_smoothing_figure.py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from types import SimpleNamespace
from marker_tracking import MarkerDetector, PointerFilter


cfg = SimpleNamespace(detect_stride=2, h_min=80, h_max=160,
                      s_min=0.35, v_min=0.12, min_area=15)

det = MarkerDetector(cfg)

f_exp  = PointerFilter(min_alpha=0.3, max_alpha=0.3, dead_zone=0.0)
f_adap = PointerFilter(dead_zone=0.0)
f_full = PointerFilter()

raw, exp, adap, full = [], [], [], []
cap = cv2.VideoCapture(1)
n_frames = 200

while len(raw) < n_frames:
    ok, frame = cap.read()
    if not ok:
        break
    m = det.detect(frame)
    raw.append(m[0] if m is not None else np.nan)
    for f, out in ((f_exp, exp), (f_adap, adap), (f_full, full)):
        p, _ = f.update(m)
        out.append(p[0] if p is not None else np.nan)

    cv2.putText(frame, f"{len(raw)}/{n_frames}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("recording (ESC to stop)", frame)
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()


start_frame = 50

fig, ax = plt.subplots(figsize=(14, 5))
frames = np.arange(start_frame, len(raw))

ax.plot(frames, raw[start_frame:], label="Raw detection",
        alpha=0.4, color="gray")
ax.plot(frames, exp[start_frame:], label="Exponential smoothing",
        color="blue", linestyle="--", linewidth=2)
ax.plot(frames, full[start_frame:], label="Adaptive + dead zone",
        color="red", linewidth=2)

ax.set_xlabel("Frame")
ax.set_ylabel("X position (px)")
ax.set_title("Pointer x-coordinate over time")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_smoothing.png", dpi=300, bbox_inches="tight")
plt.show()

# Jitter (std, px) while still
print("Jitter (std, px) while still:")
print("  raw        :", np.nanstd(raw[50:130]))
print("  exponential:", np.nanstd(exp[50:130]))
print("  full       :", np.nanstd(full[50:130]))