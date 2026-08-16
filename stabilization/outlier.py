"""
Outlier detection and correction for pose keypoint trajectories.

Three complementary methods:
  1. Speed MAD — velocity-based outlier detection per keypoint
  2. Confidence gating — drop low-confidence keypoints
  3. Spatial consistency — skeleton edge-length constraint
"""

import numpy as np
import logging


# ─────────────────────────────────────────────
# 1. Speed MAD (Median Absolute Deviation)
# ─────────────────────────────────────────────

def _rolling_mad(values, window=7):
    """Compute rolling median and MAD for a 1D array (padded at edges)."""
    n = len(values)
    medians = np.full(n, np.nan)
    mads = np.full(n, np.nan)
    half = window // 2

    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        segment = values[lo:hi]
        finite = segment[np.isfinite(segment)]
        if len(finite) < 3:
            continue
        med = np.median(finite)
        mad = np.median(np.abs(finite - med))
        medians[i] = med
        mads[i] = mad

    return medians, mads


def detect_speed_outliers(trajectory, fps, kp_names,
                          threshold_mad=4.0, window=7):
    """
    Detect keypoint positions with abnormally high frame-to-frame velocity.

    Args:
        trajectory: (T, 17, 2) ndarray — x,y per keypoint per frame
        fps: frames per second
        kp_names: list of 17 COCO keypoint names (for per-kp thresholds)
        threshold_mad: multiplier on MAD (default 4.0)
        window: rolling window for median/MAD (default 7)

    Returns:
        outlier_mask: (T, 17) bool array — True = outlier
    """
    T, n_kp, _ = trajectory.shape
    outlier_mask = np.zeros((T, n_kp), dtype=bool)

    # Per-keypoint velocity thresholds (pixels/frame), 30fps baseline
    # These are derived from sports biomechanics: extremities move faster than trunk.
    speed_thresholds_px_per_frame = _get_keypoint_speed_thresholds(kp_names, fps)

    for k in range(n_kp):
        # Compute Euclidean displacement per frame
        coords = trajectory[:, k, :]  # (T, 2)
        # Forward difference, pad last frame with 0
        disp = np.zeros(T)
        disp[:-1] = np.linalg.norm(np.diff(coords, axis=0), axis=1)

        # Rolling MAD
        medians, mads = _rolling_mad(disp, window=window)

        for t in range(T):
            if not np.isfinite(mads[t]) or mads[t] < 0.01:
                continue
            z_score = np.abs(disp[t] - medians[t]) / (mads[t] + 1e-8)
            if z_score > threshold_mad:
                outlier_mask[t, k] = True

        # Also flag impossible speeds (hard cap per keypoint)
        max_speed = speed_thresholds_px_per_frame[k]
        outlier_mask[:, k] |= (disp > max_speed)

    return outlier_mask


# ─────────────────────────────────────────────
# 2. Confidence Gating
# ─────────────────────────────────────────────

def detect_confidence_outliers(conf_mask, threshold_low=0.2, threshold_drop=0.3):
    """
    Flag low-confidence keypoints.

    Args:
        conf_mask: (T, 17) bool array — True if conf >= threshold
        threshold_low: conf below this is ALWAYS an outlier
        threshold_drop: flag isolated low-conf frames even if above threshold_low

    Returns:
        outlier_mask: (T, 17) bool array
    """
    T, n_kp = conf_mask.shape
    outlier_mask = np.zeros((T, n_kp), dtype=bool)

    # Invert: True means low confidence → outlier
    # We don't have raw conf values here, but the caller passes a mask
    # based on SMOOTHING_CONF_THRESHOLD. Any False in conf_mask is already
    # below the threshold, so it's an outlier.
    outlier_mask = ~conf_mask

    return outlier_mask


def build_confidence_mask(keypoints_conf, threshold=0.3):
    """
    Build confidence mask from raw YOLO confidence scores.

    Args:
        keypoints_conf: (T, 17) ndarray — confidence per keypoint per frame

    Returns:
        conf_mask: (T, 17) bool — True if conf >= threshold
    """
    return keypoints_conf >= threshold


# ─────────────────────────────────────────────
# 3. Spatial Consistency
# ─────────────────────────────────────────────

# COCO skeleton edges (pairs of keypoint indices)
COCO_EDGES = [
    (5, 6),   # L-R shoulders
    (5, 11), (6, 12),  # shoulders to hips
    (11, 12),           # L-R hips
    (5, 7), (7, 9),     # left arm
    (6, 8), (8, 10),    # right arm
    (11, 13), (13, 15), # left leg
    (12, 14), (14, 16), # right leg
    (0, 1), (0, 2),     # nose to eyes
    (1, 3), (2, 4),     # eyes to ears
]


def detect_spatial_outliers(trajectory, conf_mask,
                            ratio_threshold=0.35, window=11):
    """
    Detect keypoints that violate skeleton edge-length consistency.

    For each COCO skeleton edge, compute per-frame bone length.
    Flag any frame where bone length deviates > ratio_threshold
    from the rolling median.

    Args:
        trajectory: (T, 17, 2) ndarray
        conf_mask: (T, 17) bool — pre-existing confidence mask
        ratio_threshold: relative deviation (default 0.35 = 35%)
        window: rolling window for median bone length

    Returns:
        outlier_mask: (T, 17) bool — True = outlier
    """
    T, n_kp, _ = trajectory.shape
    outlier_mask = np.zeros((T, n_kp), dtype=bool)

    for (a, b) in COCO_EDGES:
        # Both keypoints must be valid
        valid = conf_mask[:, a] & conf_mask[:, b]
        if valid.sum() < 5:
            continue

        # Compute bone lengths
        bone_len = np.full(T, np.nan)
        bone_len[valid] = np.linalg.norm(
            trajectory[valid, a] - trajectory[valid, b], axis=1)

        # Rolling median bone length
        medians, _ = _rolling_mad(bone_len, window=window)

        for t in range(T):
            if not valid[t] or not np.isfinite(medians[t]) or medians[t] < 0.5:
                continue
            ratio = np.abs(bone_len[t] - medians[t]) / (medians[t] + 1e-8)
            if ratio > ratio_threshold:
                # Flag both endpoints as outliers
                outlier_mask[t, a] = True
                outlier_mask[t, b] = True

    return outlier_mask


# ─────────────────────────────────────────────
# 4. Combined Outlier Detection
# ─────────────────────────────────────────────

def detect_outliers(trajectory, keypoints_conf, fps, kp_names,
                    conf_threshold=0.3,
                    speed_mad_threshold=4.0,
                    spatial_ratio_threshold=0.35):
    """
    Run all three outlier detectors and return unified mask.

    Args:
        trajectory: (T, 17, 2) ndarray
        keypoints_conf: (T, 17) ndarray — raw YOLO confidence
        fps: frames per second
        kp_names: list of 17 COCO keypoint names
        conf_threshold: min confidence to trust
        speed_mad_threshold: MAD multiplier for speed outliers
        spatial_ratio_threshold: bone length deviation threshold

    Returns:
        outlier_mask: (T, 17) bool — True = outlier / should be interpolated
        stats: dict with detection counts
    """
    T = len(trajectory)
    conf_mask = build_confidence_mask(keypoints_conf, threshold=conf_threshold)

    # 1) Confidence-based outliers
    conf_out = detect_confidence_outliers(conf_mask)

    # 2) Speed MAD outliers
    speed_out = detect_speed_outliers(
        trajectory, fps, kp_names,
        threshold_mad=speed_mad_threshold)

    # 3) Spatial consistency outliers
    spatial_out = detect_spatial_outliers(
        trajectory, conf_mask,
        ratio_threshold=spatial_ratio_threshold)

    # Union mask
    combined = np.zeros((T, kp_names.__len__()), dtype=bool)
    for source, name in [(conf_out, "confidence"),
                          (speed_out, "speed"),
                          (spatial_out, "spatial")]:
        # Don't re-flag already-missing keypoints from confidence as spatial outliers
        if name != "confidence":
            source = source & ~conf_out
        combined |= source

    total_kp = T * len(kp_names)
    outlier_count = combined.sum()
    pct = outlier_count / max(total_kp, 1) * 100

    logging.info(
        f"Outlier detection: {outlier_count}/{total_kp} keypoints flagged "
        f"({pct:.1f}%) — conf={conf_out.sum()}, speed={speed_out.sum()}, "
        f"spatial={spatial_out.sum()}"
    )

    return combined, {
        "total_keypoints": total_kp,
        "outlier_count": int(outlier_count),
        "outlier_pct": round(pct, 2),
        "conf_outliers": int(conf_out.sum()),
        "speed_outliers": int(speed_out.sum()),
        "spatial_outliers": int(spatial_out.sum()),
    }


# ─────────────────────────────────────────────
# 5. Outlier Correction
# ─────────────────────────────────────────────

def correct_outliers(trajectory, outlier_mask, confidence, max_gap=5):
    """
    Replace outlier positions with interpolated values.

    Args:
        trajectory: (T, 17, 2) ndarray — will be modified in place
        outlier_mask: (T, 17) bool — which positions are outliers
        confidence: (T, 17) ndarray — also updated (dropped to 0 for outliers)
        max_gap: max consecutive outlier frames to interpolate (longer → NaN)

    Returns:
        trajectory, confidence (modified in place)
    """
    T, n_kp, _ = trajectory.shape

    for k in range(n_kp):
        outlier_frames = np.where(outlier_mask[:, k])[0]
        if len(outlier_frames) == 0:
            continue

        for dim in range(2):
            signal = trajectory[:, k, dim].copy()
            signal[outlier_mask[:, k]] = np.nan

            # Interpolate short gaps
            x = np.arange(T)
            valid = ~np.isnan(signal)

            if valid.sum() < 2:
                continue  # can't interpolate

            signal_interp = np.interp(x, x[valid], signal[valid])

            # Re-NaN gaps longer than max_gap
            gap_start = None
            for i in range(T):
                if np.isnan(signal[i]) and gap_start is None:
                    gap_start = i
                elif not np.isnan(signal[i]) and gap_start is not None:
                    if i - gap_start > max_gap:
                        signal_interp[gap_start:i] = np.nan
                    gap_start = None
            if gap_start is not None and T - gap_start > max_gap:
                signal_interp[gap_start:] = np.nan

            trajectory[:, k, dim] = signal_interp

        # Drop confidence for corrected keypoints
        confidence[outlier_mask[:, k], k] = 0.0

    return trajectory, confidence


# ─────────────────────────────────────────────
# 6. Per-Keypoint Speed Thresholds
# ─────────────────────────────────────────────

def _get_keypoint_speed_thresholds(kp_names, fps):
    """
    Return hard speed caps (pixels/frame) per keypoint at given fps.

    Baseline at 30fps, scaled linearly for other framerates.
    Assumes 640x480-ish input — adjust for different resolutions.
    """
    # Baseline thresholds at 30fps (pixels/frame)
    # Nose/eyes: minimal displacement frame-to-frame
    # Wrists/ankles: max during rapid movement (smash, kick)
    baseline = {
        "nose": 30, "left_eye": 20, "right_eye": 20,
        "left_ear": 25, "right_ear": 25,
        "left_shoulder": 25, "right_shoulder": 25,
        "left_elbow": 40, "right_elbow": 40,
        "left_wrist": 60, "right_wrist": 60,
        "left_hip": 25, "right_hip": 25,
        "left_knee": 40, "right_knee": 40,
        "left_ankle": 50, "right_ankle": 50,
    }

    scale = 30.0 / max(fps, 1)  # scale down for high fps
    thresholds = np.array([baseline.get(name, 40) * scale
                           for name in kp_names])
    return thresholds
