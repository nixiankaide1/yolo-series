"""Skeleton topology, keypoint indices, joint angle definitions."""

import numpy as np

# 0-based keypoint index constants
KP: dict[str, int] = {
    "nose": 0, "left_eye": 1, "right_eye": 2,
    "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}

# Joint definitions: (proximal_kp, center_kp, distal_kp, cn_name)
JOINT_DEFS: dict[str, tuple[str, str, str, str]] = {
    "left_elbow":    ("left_shoulder", "left_elbow",  "left_wrist", "左肘"),
    "right_elbow":   ("right_shoulder", "right_elbow", "right_wrist", "右肘"),
    "left_shoulder": ("left_elbow", "left_shoulder", "left_hip", "左肩"),
    "right_shoulder": ("right_elbow", "right_shoulder", "right_hip", "右肩"),
    "left_hip":      ("left_shoulder", "left_hip", "left_knee", "左髋"),
    "right_hip":     ("right_shoulder", "right_hip", "right_knee", "右髋"),
    "left_knee":     ("left_hip", "left_knee", "left_ankle", "左膝"),
    "right_knee":    ("right_hip", "right_knee", "right_ankle", "右膝"),
    "left_ankle":    ("left_knee", "left_ankle", "left_toe_approx", "左踝"),
    "right_ankle":   ("right_knee", "right_ankle", "right_toe_approx", "右踝"),
}

# Special angles
SPECIAL_ANGLES: dict[str, str] = {
    "trunk_inclination": "躯干倾角",
    "neck_angle": "颈部角度",
}


def get_toe_approx(ankle_xy: np.ndarray, knee_xy: np.ndarray) -> np.ndarray:
    """Approximate toe position from ankle and knee."""
    vec = ankle_xy - knee_xy
    toe = ankle_xy + vec * 0.4
    toe[1] += 10  # slight downward offset in image coords
    return toe


def get_hand_end(wrist_xy: np.ndarray, elbow_xy: np.ndarray) -> np.ndarray:
    """Approximate hand endpoint from wrist and elbow."""
    return wrist_xy + (wrist_xy - elbow_xy) * 0.3


def get_midpoint(kp1_xy: np.ndarray, kp2_xy: np.ndarray) -> np.ndarray:
    """Midpoint between two keypoints."""
    return (kp1_xy + kp2_xy) / 2.0
