import os
import torch

# COCO 17-keypoint standard names
COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

COCO_KEYPOINT_NAMES_CN = {
    "nose": "鼻子", "left_eye": "左眼", "right_eye": "右眼",
    "left_ear": "左耳", "right_ear": "右耳",
    "left_shoulder": "左肩", "right_shoulder": "右肩",
    "left_elbow": "左肘", "right_elbow": "右肘",
    "left_wrist": "左腕", "right_wrist": "右腕",
    "left_hip": "左髋", "right_hip": "右髋",
    "left_knee": "左膝", "right_knee": "右膝",
    "left_ankle": "左踝", "right_ankle": "右踝",
}

DEVICE_DEFAULT = "cuda" if torch.cuda.is_available() else "cpu"

POSE_MODELS = [
    "yolo11n-pose.pt", "yolo11s-pose.pt", "yolo11m-pose.pt",
    "yolo11l-pose.pt", "yolo11x-pose.pt",
]

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "pose")
EXPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "exports")

CONFIDENCE_THRESHOLD = 0.3

# ── Temporal smoothing (Butterworth low-pass filter) ──
SMOOTHING_DEFAULT_ENABLED = True
SMOOTHING_DEFAULT_CUTOFF = 10.0  # Hz
SMOOTHING_ORDER = 4
SMOOTHING_MIN_FRAMES = 16  # > filtfilt padlen (3 * order = 15 for order=4)

# ── Keypoint stabilization (Phase 1: outlier + OneEuro + enhanced interp) ──

# Outlier detection
OUTLIER_CONF_THRESHOLD = 0.2       # drop keypoints below this confidence
OUTLIER_SPEED_MAD_THRESHOLD = 4.0  # MAD multiplier for velocity outliers
OUTLIER_SPATIAL_RATIO = 0.35       # bone length deviation threshold (35%)

# OneEuro adaptive filter
ONEEURO_MIN_CUTOFF = 0.8           # Hz — lower = more smoothing
ONEEURO_BETA = 0.4                 # speed coefficient
ONEEURO_BETA_MIN = 0.2             # beta for high-confidence keypoints
ONEEURO_BETA_MAX = 0.6             # beta for low-confidence keypoints

# Interpolation
INTERP_MAX_LINEAR_GAP = 5          # frames — use linear interpolation
INTERP_MAX_CUBIC_GAP = 15          # frames — use cubic spline

# ── Keypoint stabilization Phase 2: Kalman + adaptive Butterworth + per-kp params ──

# Kalman filter (constant acceleration model)
KALMAN_ENABLED = True
KALMAN_POS_NOISE = 0.05            # position process noise
KALMAN_VEL_NOISE = 1.0             # velocity process noise
KALMAN_ACC_NOISE = 5.0             # acceleration process noise
KALMAN_BASE_R = 50.0               # base observation noise (scaled by 1/conf)
KALMAN_RTS_SMOOTHER = True         # forward-backward RTS smoothing

# Adaptive Butterworth: cutoff varies with per-keypoint motion speed
ADAPTIVE_BUTTERWORTH_MIN_CUTOFF = 4.0   # Hz — for slow/static segments
ADAPTIVE_BUTTERWORTH_MAX_CUTOFF = 14.0  # Hz — for explosive movements

# Keypoint-specific OneEuro parameters (fine-tuning)
# Groups: "trunk", "limb_proximal", "limb_distal", "head"
# Each group has (min_cutoff_multiplier, beta_multiplier) relative to defaults
KEYPOINT_ONEEURO_GROUPS = {
    "nose":        "head",
    "left_eye":    "head",   "right_eye":   "head",
    "left_ear":    "head",   "right_ear":   "head",
    "left_shoulder": "trunk", "right_shoulder": "trunk",
    "left_hip":    "trunk",  "right_hip":   "trunk",
    "left_elbow":  "limb_proximal", "right_elbow": "limb_proximal",
    "left_knee":   "limb_proximal", "right_knee":  "limb_proximal",
    "left_wrist":  "limb_distal",   "right_wrist": "limb_distal",
    "left_ankle":  "limb_distal",   "right_ankle": "limb_distal",
}

KEYPOINT_GROUP_PARAMS = {
    "head":           {"min_cutoff_scale": 0.8, "beta_scale": 0.7},   # less smoothing, preserve detail
    "trunk":          {"min_cutoff_scale": 1.0, "beta_scale": 1.0},   # baseline
    "limb_proximal":  {"min_cutoff_scale": 1.1, "beta_scale": 1.2},   # slightly more responsive
    "limb_distal":    {"min_cutoff_scale": 1.3, "beta_scale": 1.5},   # most responsive (wrists/ankles)
}

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EXPORTS_DIR, exist_ok=True)
