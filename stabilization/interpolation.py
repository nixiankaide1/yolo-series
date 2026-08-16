"""
Enhanced interpolation for keypoint trajectory gaps.

Supports:
  - Linear interpolation (short gaps ≤5 frames)
  - Cubic spline (medium gaps 6-15 frames)
  - Long gaps left as NaN (will be filled by subsequent filtering)
"""

import numpy as np
from scipy.interpolate import CubicSpline
import logging


def interpolate_trajectory(trajectory, confidence,
                           max_linear_gap=5,
                           max_cubic_gap=15):
    """
    Fill NaN/invalid positions in keypoint trajectory.

    Strategy (per keypoint, per dimension):
      1. Gaps ≤ max_linear_gap → linear interpolation
      2. Gaps ≤ max_cubic_gap  → cubic spline interpolation
      3. Gaps >  max_cubic_gap  → leave as NaN

    Args:
        trajectory: (T, 17, 2) ndarray — may be modified in place
        confidence: (T, 17) ndarray — used to identify invalid frames
        max_linear_gap: max consecutive NaN frames for linear interp
        max_cubic_gap: max consecutive NaN frames for cubic spline interp

    Returns:
        trajectory, confidence (modified in place)
        stats: dict with interpolation counts
    """
    T, n_kp, _ = trajectory.shape
    stats = {"linear_filled": 0, "cubic_filled": 0, "left_nan": 0}

    for k in range(n_kp):
        for dim in range(2):
            signal = trajectory[:, k, dim].copy()
            is_nan = np.isnan(signal)
            if not is_nan.any():
                continue

            # Identify contiguous NaN gaps
            gaps = _find_gaps(is_nan)

            # Work on a copy
            filled = signal.copy()
            valid = ~np.isnan(filled)
            valid_indices = np.where(valid)[0]

            if len(valid_indices) < 2:
                # Can't interpolate with < 2 points
                stats["left_nan"] += 1
                continue

            for start, end in gaps:
                gap_len = end - start
                if gap_len <= max_linear_gap:
                    # Linear interpolation
                    if start > 0 and end < T:
                        try:
                            filled[start:end] = np.interp(
                                np.arange(start, end),
                                valid_indices,
                                filled[valid_indices]
                            )
                            stats["linear_filled"] += 1
                        except Exception:
                            pass
                    elif start == 0 and end < T:
                        # Edge case: gap at beginning — use first valid value
                        filled[:end] = filled[end]
                        stats["linear_filled"] += 1
                    elif end == T and start > 0:
                        # Edge case: gap at end — use last valid value
                        filled[start:] = filled[start - 1]
                        stats["linear_filled"] += 1

                elif gap_len <= max_cubic_gap:
                    # Cubic spline interpolation
                    try:
                        # Build spline on valid points only
                        x_valid = valid_indices
                        y_valid = filled[valid_indices]
                        cs = CubicSpline(x_valid, y_valid, bc_type='natural')
                        filled[start:end] = cs(np.arange(start, end))
                        stats["cubic_filled"] += 1
                    except Exception:
                        # Fallback to linear if cubic fails
                        try:
                            filled[start:end] = np.interp(
                                np.arange(start, end),
                                valid_indices,
                                filled[valid_indices]
                            )
                        except Exception:
                            pass

                else:
                    stats["left_nan"] += 1

            trajectory[:, k, dim] = filled

    total_ops = stats["linear_filled"] + stats["cubic_filled"] + stats["left_nan"]
    if total_ops > 0:
        logging.info(
            f"Interpolation: {stats['linear_filled']} linear, "
            f"{stats['cubic_filled']} cubic, {stats['left_nan']} gaps too large"
        )

    return trajectory, confidence, stats


def _find_gaps(is_nan):
    """Find start and end indices of contiguous NaN runs."""
    gaps = []
    in_gap = False
    gap_start = 0
    for i, val in enumerate(is_nan):
        if val and not in_gap:
            gap_start = i
            in_gap = True
        elif not val and in_gap:
            gaps.append((gap_start, i))
            in_gap = False
    if in_gap:
        gaps.append((gap_start, len(is_nan)))
    return gaps
