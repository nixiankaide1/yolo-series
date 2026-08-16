"""
Temporal keypoint stabilization pipeline — Phase 2.

Full pipeline (6 stages):
  1. Outlier detection  (speed MAD + confidence + spatial consistency)
  2. Outlier correction  (interpolation of flagged keypoints)
  3. Enhanced gap filling (linear + cubic spline)
  4. Kalman filter        (CA model, confidence-adaptive, RTS smoother)
  5. OneEuro adaptive     (keypoint-group differentiated params)
  6. Butterworth low-pass (adaptive cutoff based on motion speed)

All stages are optional; enable/disable via parameters.
"""

import logging
import numpy as np
from scipy.signal import butter, filtfilt

from utils.config import (
    COCO_KEYPOINT_NAMES,
    SMOOTHING_MIN_FRAMES,
    OUTLIER_CONF_THRESHOLD,
    OUTLIER_SPEED_MAD_THRESHOLD,
    OUTLIER_SPATIAL_RATIO,
    ONEEURO_MIN_CUTOFF,
    ONEEURO_BETA,
    ONEEURO_BETA_MIN,
    ONEEURO_BETA_MAX,
    INTERP_MAX_LINEAR_GAP,
    INTERP_MAX_CUBIC_GAP,
    KALMAN_ENABLED,
    KALMAN_POS_NOISE,
    KALMAN_VEL_NOISE,
    KALMAN_ACC_NOISE,
    KALMAN_BASE_R,
    KALMAN_RTS_SMOOTHER,
    ADAPTIVE_BUTTERWORTH_MIN_CUTOFF,
    ADAPTIVE_BUTTERWORTH_MAX_CUTOFF,
    KEYPOINT_ONEEURO_GROUPS,
    KEYPOINT_GROUP_PARAMS,
)


# ─────────────────────────────────────────────
# Butterworth low-pass
# ─────────────────────────────────────────────

def butterworth_lowpass(data, fps, cutoff=10.0, order=4):
    """Zero-phase Butterworth low-pass filter (filtfilt)."""
    n = len(data)
    min_padlen = 3 * order
    if n <= min_padlen:
        return data
    nyquist = 0.5 * fps
    if cutoff >= nyquist:
        return data
    b, a = butter(order, cutoff / nyquist, btype='low')
    padlen = min(3 * order, n - 1)
    return filtfilt(b, a, data, padlen=padlen)


# ─────────────────────────────────────────────
# Adaptive Butterworth cutoff
# ─────────────────────────────────────────────

def _compute_adaptive_cutoffs(trajectory, fps,
                               min_cutoff=4.0, max_cutoff=14.0):
    """
    Compute per-frame, per-keypoint adaptive cutoff frequencies
    based on local motion speed.

    Fast motion → higher cutoff (preserve detail)
    Slow/static → lower cutoff (more smoothing)

    Returns:
        cutoffs: (T, 17) ndarray — Hz per frame per keypoint
    """
    T, n_kp, _ = trajectory.shape
    cutoffs = np.full((T, n_kp), (min_cutoff + max_cutoff) / 2)

    # Compute per-keypoint velocities
    for k in range(n_kp):
        coords = trajectory[:, k, :]
        # Forward difference
        vel = np.zeros(T)
        vel[:-1] = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        vel[-1] = vel[-2]

        # Normalize velocity to [0, 1] relative to max across keypoints
        v_max = np.nanmax(vel)
        if v_max < 1.0:
            # Static scene — use min cutoff
            cutoffs[:, k] = min_cutoff
            continue

        v_norm = np.clip(vel / v_max, 0.0, 1.0)

        # Map normalized velocity to cutoff range
        # Use sqrt for nonlinear mapping: slow→aggressive smoothing, fast→quick rise
        cutoffs[:, k] = min_cutoff + (max_cutoff - min_cutoff) * np.sqrt(v_norm)

    return cutoffs


# ─────────────────────────────────────────────
# Keypoint-specific OneEuro parameters
# ─────────────────────────────────────────────

def _get_keypoint_oneeuro_params(kp_idx, kp_name,
                                  base_min_cutoff, base_beta):
    """
    Get scaled OneEuro parameters for a specific keypoint based on its
    biomechanical group (trunk/limb_proximal/limb_distal/head).
    """
    group = KEYPOINT_ONEEURO_GROUPS.get(kp_name, "trunk")
    params = KEYPOINT_GROUP_PARAMS.get(group, {"min_cutoff_scale": 1.0, "beta_scale": 1.0})

    return {
        "min_cutoff": base_min_cutoff * params["min_cutoff_scale"],
        "beta": base_beta * params["beta_scale"],
    }


# ─────────────────────────────────────────────
# Full stabilization pipeline
# ─────────────────────────────────────────────

def stabilize_keypoints(frames_kp, fps,
                        enable_outlier=True,
                        enable_kalman=True,
                        enable_oneeuro=True,
                        enable_butterworth=True,
                        enable_adaptive_butterworth=True,
                        butterworth_cutoff=10.0,
                        progress_callback=None):
    """
    Full 6-stage stabilization pipeline for video keypoint data.

    Args:
        frames_kp: list of frame data dicts (from video_processor)
        fps: frames per second
        enable_outlier: run outlier detection + correction
        enable_kalman: run Kalman filter (CA model, RTS smoother)
        enable_oneeuro: run OneEuro adaptive filter (keypoint-differentiated)
        enable_butterworth: run Butterworth low-pass
        enable_adaptive_butterworth: use adaptive cutoff based on motion speed
        butterworth_cutoff: fixed cutoff if adaptive is disabled
        progress_callback: callable(pct, message)

    Returns:
        frames_kp (modified in place)
        stats: dict with pipeline statistics
    """
    T = len(frames_kp)
    stats = {
        "total_frames": T,
        "fps": fps,
        "stages": [],
    }

    if T < 3 or fps <= 1:
        logging.warning(f"帧数不足({T})或FPS过低({fps})，跳过稳定化")
        return frames_kp, stats

    n_kp = 17

    # ── Step 0: Extract selected-subject trajectory ──
    trajectory = np.full((T, n_kp, 2), np.nan, dtype=np.float64)
    keypoints_conf = np.zeros((T, n_kp), dtype=np.float64)

    for t, fd in enumerate(frames_kp):
        kp_xy = fd["keypoints_xy"]
        kp_conf = fd["keypoints_conf"]
        best = fd.get("best_idx", 0)
        if best >= len(kp_xy):
            continue
        trajectory[t] = kp_xy[best]
        keypoints_conf[t] = kp_conf[best]

    # ── Stage 1: Outlier detection ──
    if enable_outlier:
        if progress_callback:
            progress_callback(0.05, "① 离群值检测...")

        from stabilization.outlier import (
            detect_outliers, correct_outliers,
        )

        outlier_mask, outlier_stats = detect_outliers(
            trajectory, keypoints_conf, fps, COCO_KEYPOINT_NAMES,
            conf_threshold=OUTLIER_CONF_THRESHOLD,
            speed_mad_threshold=OUTLIER_SPEED_MAD_THRESHOLD,
            spatial_ratio_threshold=OUTLIER_SPATIAL_RATIO,
        )
        stats["outlier"] = outlier_stats
        stats["stages"].append("outlier")

        trajectory, keypoints_conf = correct_outliers(
            trajectory, outlier_mask, keypoints_conf, max_gap=INTERP_MAX_LINEAR_GAP
        )

    # ── Stage 2: Gap filling ──
    if progress_callback:
        progress_callback(0.15, "② 缺失帧插值...")

    from stabilization.interpolation import interpolate_trajectory
    trajectory, keypoints_conf, interp_stats = interpolate_trajectory(
        trajectory, keypoints_conf,
        max_linear_gap=INTERP_MAX_LINEAR_GAP,
        max_cubic_gap=INTERP_MAX_CUBIC_GAP,
    )
    stats["interpolation"] = interp_stats
    stats["stages"].append("interpolation")

    # ── Stage 3: Kalman filter ──
    if enable_kalman:
        if progress_callback:
            progress_callback(0.30, "③ Kalman 滤波 (CA模型 + RTS平滑)...")

        from stabilization.kalman import apply_kalman_to_trajectory
        trajectory = apply_kalman_to_trajectory(
            trajectory, keypoints_conf, fps,
            pos_noise=KALMAN_POS_NOISE,
            vel_noise=KALMAN_VEL_NOISE,
            acc_noise=KALMAN_ACC_NOISE,
            base_r=KALMAN_BASE_R,
            forward_backward=KALMAN_RTS_SMOOTHER,
            progress_callback=progress_callback,
        )
        stats["stages"].append("kalman")

    # ── Stage 4: OneEuro adaptive filter (keypoint-differentiated) ──
    if enable_oneeuro:
        if progress_callback:
            progress_callback(0.55, "④ OneEuro 自适应滤波 (关键点差异化)...")

        from stabilization.oneeuro import OneEuroFilter2D

        smoothed = trajectory.copy()

        for k in range(n_kp):
            kp_name = COCO_KEYPOINT_NAMES[k]
            params = _get_keypoint_oneeuro_params(
                k, kp_name, ONEEURO_MIN_CUTOFF, ONEEURO_BETA
            )

            f = OneEuroFilter2D(
                freq=fps,
                min_cutoff=params["min_cutoff"],
                beta=params["beta"],
            )

            for t in range(T):
                x, y = trajectory[t, k, 0], trajectory[t, k, 1]
                if np.isnan(x) or np.isnan(y):
                    f.reset()
                    smoothed[t, k] = [np.nan, np.nan]
                    continue

                conf = keypoints_conf[t, k]
                # Confidence-adaptive beta
                adaptive_beta = ONEEURO_BETA_MAX - (ONEEURO_BETA_MAX - ONEEURO_BETA_MIN) * conf
                # Blend keypoint-group beta with confidence-adaptive beta
                beta = params["beta"] * (adaptive_beta / ONEEURO_BETA)

                sx, sy = f(x, y, beta=beta)
                smoothed[t, k] = [sx, sy]

            if progress_callback and k % 5 == 0:
                progress_callback(0.55 + 0.15 * (k / n_kp),
                                  f"④ OneEuro... {k}/{n_kp}")

        trajectory = smoothed
        stats["stages"].append("oneeuro")

    # ── Stage 5: Adaptive Butterworth ──
    if enable_butterworth:
        if progress_callback:
            progress_callback(0.75, "⑤ Butterworth 低通滤波...")

        if enable_adaptive_butterworth:
            cutoffs = _compute_adaptive_cutoffs(
                trajectory, fps,
                min_cutoff=ADAPTIVE_BUTTERWORTH_MIN_CUTOFF,
                max_cutoff=ADAPTIVE_BUTTERWORTH_MAX_CUTOFF,
            )
            stats["butterworth_mode"] = "adaptive"
        else:
            cutoffs = np.full((T, n_kp), butterworth_cutoff)
            stats["butterworth_mode"] = "fixed"

        smoothed_count = 0
        for k in range(n_kp):
            valid = ~np.isnan(trajectory[:, k, 0])
            if valid.sum() < SMOOTHING_MIN_FRAMES:
                continue

            # Use median cutoff for this keypoint
            kp_cutoff = float(np.median(cutoffs[valid, k]))
            kp_cutoff = np.clip(kp_cutoff,
                                ADAPTIVE_BUTTERWORTH_MIN_CUTOFF,
                                ADAPTIVE_BUTTERWORTH_MAX_CUTOFF)

            for dim in range(2):
                signal = trajectory[:, k, dim].copy()
                nans = np.isnan(signal)
                if nans.any():
                    x = np.arange(len(signal))
                    if (~nans).sum() < 2:
                        continue
                    signal[nans] = np.interp(x[nans], x[~nans], signal[~nans])

                signal = butterworth_lowpass(signal, fps, cutoff=kp_cutoff, order=4)
                signal[nans] = np.nan
                trajectory[:, k, dim] = signal
                smoothed_count += 1

        stats["stages"].append("butterworth")
        logging.info(
            f"Butterworth 完成: {smoothed_count // 2} 关键点, "
            f"mode={stats['butterworth_mode']}"
        )

    # ── Step 6: Write back ──
    for t, fd in enumerate(frames_kp):
        best = fd.get("best_idx", 0)
        if best < len(fd["keypoints_xy"]):
            fd["keypoints_xy"][best] = trajectory[t]

    if progress_callback:
        progress_callback(1.0, "稳定化完成")

    return frames_kp, stats


# ─────────────────────────────────────────────
# Legacy: smooth_keypoints() — backward compat
# ─────────────────────────────────────────────

def _interp_short_nan(arr, max_gap=5):
    arr = np.asarray(arr, dtype=np.float64)
    nans = np.isnan(arr)
    if not nans.any():
        return arr
    x = np.arange(len(arr))
    result = arr.copy()
    result[nans] = np.interp(x[nans], x[~nans], arr[~nans])
    gap_start = None
    for i in range(len(arr)):
        if nans[i] and gap_start is None:
            gap_start = i
        elif not nans[i] and gap_start is not None:
            if i - gap_start > max_gap:
                result[gap_start:i] = np.nan
            gap_start = None
    if gap_start is not None and len(arr) - gap_start > max_gap:
        result[gap_start:] = np.nan
    return result


def smooth_keypoints(filtered_kp, fps, cutoff=10.0, order=4):
    """Legacy: Butterworth-only smoothing. Kept for backward compatibility."""
    T = len(filtered_kp)
    if T < SMOOTHING_MIN_FRAMES or fps <= 1:
        logging.warning(f"帧数不足({T})或FPS过低({fps})，跳过滤波")
        return filtered_kp

    n_kp = 17
    trajectory = np.full((T, n_kp, 2), np.nan, dtype=np.float64)
    conf_mask = np.zeros((T, n_kp), dtype=bool)

    for t, fd in enumerate(filtered_kp):
        kp_xy = fd["keypoints_xy"]
        kp_conf = fd["keypoints_conf"]
        best = fd.get("best_idx", 0)
        if best >= len(kp_xy):
            continue
        trajectory[t] = kp_xy[best]
        conf_mask[t] = kp_conf[best] >= 0.3

    smoothed_count = 0
    for k in range(n_kp):
        valid = conf_mask[:, k]
        if valid.sum() < SMOOTHING_MIN_FRAMES:
            continue
        for dim in range(2):
            signal = trajectory[:, k, dim].copy()
            signal = _interp_short_nan(signal, max_gap=5)
            finite = ~np.isnan(signal)
            if finite.sum() < SMOOTHING_MIN_FRAMES:
                continue
            filtered_signal = signal.copy()
            all_finite = signal.copy()
            nans = np.isnan(all_finite)
            if nans.any():
                x = np.arange(len(all_finite))
                all_finite[nans] = np.interp(x[nans], x[~nans], all_finite[~nans])
            all_finite = butterworth_lowpass(all_finite, fps, cutoff, order)
            all_finite[nans] = np.nan
            trajectory[:, k, dim] = all_finite
            smoothed_count += 1

    for t, fd in enumerate(filtered_kp):
        best = fd.get("best_idx", 0)
        if best < len(fd["keypoints_xy"]):
            fd["keypoints_xy"][best] = trajectory[t]

    logging.info(
        f"已平滑 {smoothed_count // 2} 个关键点轨迹 "
        f"(Butterworth {order}阶, cutoff={cutoff}Hz)"
    )
    return filtered_kp
