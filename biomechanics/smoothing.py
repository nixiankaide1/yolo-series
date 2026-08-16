"""Temporal smoothing for keypoint trajectories — Butterworth low-pass filter."""

import logging
import numpy as np
from scipy.signal import butter, filtfilt


def butterworth_lowpass(data: np.ndarray, fps: float, cutoff: float = 10.0, order: int = 4) -> np.ndarray:
    """
    Zero-phase Butterworth low-pass filter (filtfilt).

    Args:
        data: 1D numpy array (must be finite — no NaN, length > 3*order)
        fps: sampling rate in Hz
        cutoff: -3 dB cutoff frequency in Hz
        order: filter order
    """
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


def _interp_short_nan(arr: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """Linearly interpolate short NaN runs; leave long gaps as NaN."""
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


def smooth_keypoints(
    filtered_kp: list[dict], fps: float, cutoff: float = 10.0, order: int = 4
) -> list[dict]:
    """
    Apply Butterworth low-pass filter to selected-subject keypoints across frames.

    Modifies filtered_kp in place — writes smoothed coordinates back.
    """
    from config import SMOOTHING_MIN_FRAMES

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
        valid_count = valid.sum()
        if valid_count < SMOOTHING_MIN_FRAMES:
            continue

        for dim in range(2):
            signal = trajectory[:, k, dim].copy()
            signal = _interp_short_nan(signal, max_gap=5)
            finite = ~np.isnan(signal)
            if finite.sum() < SMOOTHING_MIN_FRAMES:
                continue
            filtered = signal.copy()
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

    logging.info(f"已平滑 {smoothed_count // 2} 个关键点轨迹 (Butterworth {order}阶, cutoff={cutoff}Hz)")
    return filtered_kp
