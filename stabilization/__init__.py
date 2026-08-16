"""
Keypoint stabilization pipeline for sports motion analysis.

Provides:
  - outlier:  Speed MAD + confidence + spatial consistency detection
  - oneeuro:  Adaptive OneEuro low-pass filter
  - kalman:   Kalman filter (CA model) with RTS smoother
  - coordinates: Coordinate system transforms (flip_y, hip_relative, floor_relative)
  - interpolation: Linear + cubic spline gap filling

Typical pipeline:
  1. detect_outliers() → flag bad keypoints
  2. correct_outliers() → interpolate gaps
  3. interpolate_trajectory() → fill remaining NaN
  4. apply_kalman_to_trajectory() → Kalman predict + smooth low-conf frames
  5. apply_oneeuro_to_trajectory() → adaptive smoothing
  6. smooth_keypoints() (Butterworth, optional)
"""

from stabilization.outlier import (
    detect_outliers,
    correct_outliers,
    build_confidence_mask,
)
from stabilization.oneeuro import OneEuroFilter, OneEuroFilter2D, apply_oneeuro_to_trajectory
from stabilization.kalman import KalmanFilter2D, apply_kalman_to_trajectory
from stabilization.interpolation import interpolate_trajectory

__all__ = [
    "detect_outliers",
    "correct_outliers",
    "build_confidence_mask",
    "OneEuroFilter",
    "OneEuroFilter2D",
    "apply_oneeuro_to_trajectory",
    "KalmanFilter2D",
    "apply_kalman_to_trajectory",
    "interpolate_trajectory",
]
