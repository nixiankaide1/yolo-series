"""
Coordinate system transforms for sports biomechanics analysis.

YOLO outputs keypoints in image coordinates:
  - Origin: top-left corner of the image
  - X: right (+), Y: down (+)

This module provides three biomechanics-friendly transforms:

  1. flip_y        — Y-axis flip, origin at bottom-left
  2. hip_relative  — origin at mid-hip per frame, Y-up
  3. floor_relative — estimate floor from lowest foot, origin at floor, Y-up

All transforms preserve angle calculations (translation + Y-flip are
rigid transformations that don't change relative angles).
"""

import numpy as np
import logging


# ─────────────────────────────────────────────
# 1. Y-axis flip (bottom-left origin)
# ─────────────────────────────────────────────

def flip_y_coordinates(trajectory, image_height):
    """
    Flip Y-axis so origin is at bottom-left of image.
    
    Before: (x, y) where y=0 is top, y=height is bottom
    After:  (x, y') where y'=0 is bottom, y'=height is top
    
    Args:
        trajectory: (T, 17, 2) or (17, 2) ndarray — image coords
        image_height: int — image height in pixels
    
    Returns:
        transformed array of same shape
    """
    result = trajectory.copy()
    result[..., 1] = image_height - result[..., 1]
    return result


def flip_y_single(kp_xy, image_height):
    """Flip Y for a single frame (17, 2) array."""
    return flip_y_coordinates(kp_xy, image_height)


# ─────────────────────────────────────────────
# 2. Hip-relative coordinates
# ─────────────────────────────────────────────

def hip_relative_coordinates(trajectory, image_height=None, flip_y=True):
    """
    Set origin to mid-hip point per frame.
    
    After transform:
      - Origin = midpoint of left_hip (11) and right_hip (12)
      - If flip_y: Y-up (jump = Y increases)
    
    Args:
        trajectory: (T, 17, 2) ndarray
        image_height: required if flip_y=True
        flip_y: whether to flip Y-axis
    
    Returns:
        transformed: (T, 17, 2) ndarray
        hip_positions: (T, 2) — hip midpoints in output coords
    """
    T = len(trajectory)
    result = trajectory.copy()
    
    # Compute hip midpoints
    hip_mid = (trajectory[:, 11, :] + trajectory[:, 12, :]) / 2.0  # (T, 2)
    
    if flip_y and image_height is not None:
        result = flip_y_coordinates(result, image_height)
        hip_mid[:, 1] = image_height - hip_mid[:, 1]
    
    # Translate so hip midpoint is at origin
    result[:, :, 0] -= hip_mid[:, 0:1]
    result[:, :, 1] -= hip_mid[:, 1:2]
    
    # Hip positions in output frame (should be near zero)
    hip_out = (hip_mid - hip_mid)  # always (0, 0)
    
    return result, hip_out


def hip_relative_single(kp_xy, image_height=None, flip_y=True):
    """Transform single frame (17, 2) to hip-relative coordinates."""
    result = kp_xy.copy()
    hip_mid = (kp_xy[11] + kp_xy[12]) / 2.0
    
    if flip_y and image_height is not None:
        result[:, 1] = image_height - result[:, 1]
        hip_mid[1] = image_height - hip_mid[1]
    
    result[:, 0] -= hip_mid[0]
    result[:, 1] -= hip_mid[1]
    
    return result, hip_mid


# ─────────────────────────────────────────────
# 3. Floor-relative coordinates
# ─────────────────────────────────────────────

def estimate_floor(trajectory, fps,
                   percentile=3.0,
                   window_seconds=2.0,
                   keypoint_indices=(15, 16)):
    """
    Estimate floor level from lowest foot positions.
    
    Uses a rolling minimum approach: for each frame, look at the
    lowest foot position within a time window, then take a low
    percentile as the floor estimate.
    
    Args:
        trajectory: (T, 17, 2) ndarray — image coords
        fps: frames per second
        percentile: percentile to use (default 3 = lowest 3%)
        window_seconds: rolling window size in seconds
        keypoint_indices: which keypoints to check (default: ankles)
    
    Returns:
        floor_y: float — estimated floor Y in image coords
                  (lower pixel value = closer to image top = higher floor)
        floor_y_flipped: float — Y in flipped coords (0 = floor, positive = height)
        image_height: int — inferred from trajectory range
    """
    T = len(trajectory)
    window_frames = max(1, int(window_seconds * fps))
    
    # Get foot Y coordinates (image coords: larger Y = lower in image)
    foot_y = np.full(T, np.nan)
    for t in range(T):
        valid_ys = []
        for kp in keypoint_indices:
            y = trajectory[t, kp, 1]
            if np.isfinite(y) and y > 0:
                valid_ys.append(y)
        if valid_ys:
            foot_y[t] = min(valid_ys)  # lowest foot = highest Y value
    
    # Rolling minimum within window
    rolling_min = np.full(T, np.nan)
    for t in range(T):
        lo = max(0, t - window_frames // 2)
        hi = min(T, t + window_frames // 2 + 1)
        segment = foot_y[lo:hi]
        if np.isfinite(segment).sum() > 0:
            rolling_min[t] = np.percentile(segment[np.isfinite(segment)], percentile)
    
    # Global floor estimate: median of rolling minima
    valid_mins = rolling_min[np.isfinite(rolling_min)]
    if len(valid_mins) == 0:
        logging.warning("无法估算地面高度，使用图像底部")
        image_height = int(np.nanmax(trajectory[:, :, 1]) * 1.1)
        return image_height, 0.0, image_height
    
    floor_y = float(np.median(valid_mins))
    
    # Add small margin (2% of visible height)
    y_max = np.nanmax(trajectory[:, :, 1])
    y_min = np.nanmin(trajectory[:, :, 1])
    image_height = int((y_max - y_min) * 1.1)
    margin = (y_max - y_min) * 0.02
    floor_y += margin
    
    # Flipped: floor = 0
    floor_y_flipped = image_height - floor_y
    
    return floor_y, floor_y_flipped, image_height


def floor_relative_coordinates(trajectory, fps,
                                percentile=3.0,
                                keypoint_indices=(15, 16)):
    """
    Transform to floor-relative coordinates (Y-up).
    
    After transform:
      - Y = 0 at floor level
      - Y > 0 above floor (jump height)
      - X remains in pixel units, centered on image midpoint
    
    Args:
        trajectory: (T, 17, 2) ndarray — image coords
        fps: frames per second
        percentile: for floor estimation
        keypoint_indices: which keypoints to use for floor estimation
    
    Returns:
        transformed: (T, 17, 2) ndarray — floor-relative, Y-up
        floor_y_flipped: float — floor level in output coords (always 0)
        image_height: int — estimated image height
    """
    T = len(trajectory)
    
    # Estimate floor
    floor_y_image, _, image_height = estimate_floor(
        trajectory, fps, percentile=percentile,
        keypoint_indices=keypoint_indices
    )
    
    # Flip Y (origin at bottom)
    result = trajectory.copy()
    result[..., 1] = image_height - result[..., 1]
    
    # Shift so floor = 0
    floor_y_flipped = image_height - floor_y_image
    result[..., 1] -= floor_y_flipped
    
    return result, floor_y_flipped, image_height


# ─────────────────────────────────────────────
# 4. Unified transform function
# ─────────────────────────────────────────────

def transform_trajectory(trajectory, fps,
                          coord_system="flip_y",
                          image_height=None):
    """
    Apply coordinate transform to full trajectory.
    
    Args:
        trajectory: (T, 17, 2) ndarray — image coords
        fps: frames per second
        coord_system: "raw" | "flip_y" | "hip_relative" | "floor_relative"
        image_height: required for flip_y; auto-estimated if None
    
    Returns:
        transformed: (T, 17, 2) ndarray
        meta: dict with transform metadata
    """
    if coord_system == "raw":
        return trajectory, {"system": "image_pixels", "origin": "top-left",
                           "y_direction": "down"}

    if image_height is None:
        image_height = int(np.nanmax(trajectory[..., 1]) * 1.1)

    if coord_system == "flip_y":
        result = flip_y_coordinates(trajectory, image_height)
        return result, {"system": "flip_y", "origin": "bottom-left",
                        "y_direction": "up", "image_height": image_height}

    elif coord_system == "hip_relative":
        result, _ = hip_relative_coordinates(
            trajectory, image_height=image_height, flip_y=True
        )
        return result, {"system": "hip_relative", "origin": "mid-hip",
                        "y_direction": "up", "image_height": image_height}

    elif coord_system == "floor_relative":
        result, floor_y, img_h = floor_relative_coordinates(
            trajectory, fps
        )
        return result, {"system": "floor_relative", "origin": "floor",
                        "y_direction": "up", "floor_y": 0.0,
                        "image_height": img_h}

    else:
        raise ValueError(f"Unknown coordinate system: {coord_system}")
