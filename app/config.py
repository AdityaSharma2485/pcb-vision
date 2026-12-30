"""
PCB Vision v1.0 — Configuration
"""
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
PROFILES_DIR = PROJECT_ROOT / "profiles"
EXPORT_DIR   = PROJECT_ROOT / "exports"
ASSETS_DIR   = PROJECT_ROOT / "assets"
ALERT_WAV    = ASSETS_DIR / "alert.wav"

MODEL_PT     = MODELS_DIR / "pcb_yolo11s_v2.pt"
MODEL_PATH   = MODEL_PT

# ── Class Definitions (used by all other files) ──────────
CLASS_NAMES = [
    "Short_circuit", "damged", "lack_of_part",
    "miss_welding", "redundant", "slug", "spillover",
]

CLASS_DISPLAY = {
    "Short_circuit": "Short Circuit", "damged": "Damaged",
    "lack_of_part": "Lack of Part", "miss_welding": "Miss Welding",
    "redundant": "Redundant", "slug": "Slug", "spillover": "Spillover",
}

CLASS_COLORS_BGR = {
    "Short_circuit": (0, 0, 255), "damged": (0, 100, 255),
    "lack_of_part": (0, 200, 255), "miss_welding": (255, 0, 150),
    "redundant": (255, 0, 0), "slug": (0, 180, 0), "spillover": (200, 0, 200),
}

CLASS_HEX = {
    "Short_circuit": "#FF0000", "damged": "#FF6400",
    "lack_of_part": "#FFC800", "miss_welding": "#9600FF",
    "redundant": "#0000FF", "slug": "#00B400", "spillover": "#C800C8",
}

# Derived from training_results/BoxF1_curve.png (overall F1 peaks at 0.85 @ 0.382;
# redundant recall drops to 0 above ~0.55).
CLASS_THRESHOLDS = {
    "Short_circuit": 0.45, "damged": 0.45, "lack_of_part": 0.45,
    "miss_welding": 0.45, "slug": 0.55, "spillover": 0.40, "redundant": 0.38,
}

DEFAULT_CONF         = 0.38
LINE_STOP_WINDOW     = 10
LINE_STOP_THRESHOLD  = 3
DEFAULT_IP_URL       = "http://192.168.1.5:8080/video"
WEBCAM_INDEX         = 0
INFERENCE_SIZE       = 640

APP_TITLE      = "PCB Vision v1.0"
WINDOW_WIDTH   = 1280
WINDOW_HEIGHT  = 800

# ── Multi-Client Profile System (for future use) ────────
DEFAULT_PROFILE = "default"

def load_profile(profile_name=DEFAULT_PROFILE):
    profile_dir = PROFILES_DIR / profile_name
    config_path = profile_dir / "profile.json"
    model_path  = profile_dir / "model.pt"

    if not model_path.exists():
        model_path = MODEL_PT

    if config_path.exists():
        with open(config_path, "r") as f:
            config = json.load(f)
    else:
        config = {
            "class_names": CLASS_NAMES,
            "class_thresholds": CLASS_THRESHOLDS,
            "default_conf": DEFAULT_CONF,
            "line_stop_window": LINE_STOP_WINDOW,
            "line_stop_threshold": LINE_STOP_THRESHOLD,
        }

    config["model_path"] = model_path
    config["profile_name"] = profile_name
    return config