"""Central configuration (saved to / loaded from config.json).

Every tunable value of the project lives here so that nothing has to be edited
in the source code during a demonstration: camera index, window placement,
filter constants, PDF folders, file names...
"""
import json
import os
from dataclasses import dataclass, field, asdict

CONFIG_PATH = "config.json"


@dataclass
class Config:
    # ---- board (projected interface) size in "board pixels" ------------------
    board_w: int = 1280
    board_h: int = 720
    # ---- camera ---------------------------------------------------------------
    camera_index: int = 1
    cam_w: int = 640
    cam_h: int = 480
    intrinsics_path: str = "intrinsics.npz"   # optional (calibrate_intrinsics.py)
    flip_x: bool = False                      # mirror horizontal hand movement when needed
    # ---- finger tracking (MediaPipe) -------------------------------------------
    hand_max_hands: int = 2
    # ---- pointer stabilisation (board pixels) --------------------------------
    filt_min_alpha: float = 0.25
    filt_max_alpha: float = 0.85
    filt_speed_ref: float = 120.0
    filt_dead_zone: float = 3.0
    hold_frames: int = 8      # frames during which a lost pointer is kept
    # ---- presenter remote -------------------------------------------------------
    # The remote's two buttons arrive as MOUSE buttons on the board window:
    # left button = "Previous", right button = "Next" (see App.remote).
    debounce_s: float = 0.15  # presses of the same button closer than this are ignored
    # ---- board window -----------------------------------------------------------
    fullscreen: bool = True               # f toggles it at run time
    window_pos: list = field(default_factory=lambda: [0, 0])   # top-left of the board window on the
                                          # desktop: e.g. [1920, 0] puts it on a projector set as 2nd screen
    # ---- PDF page -----------------------------------------------------------------
    pdf_dirs: list = field(default_factory=lambda: ["pdfs", "~/Documents", "~/Downloads", "~/Desktop"])
    # ---- files ----------------------------------------------------------------
    calib_path: str = "calibration.json"

    # ------------------------------------------------------------------------
    @staticmethod
    def load(path: str = CONFIG_PATH) -> "Config":
        cfg = Config()
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            for k, v in data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        return cfg

    def save(self, path: str = CONFIG_PATH) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)