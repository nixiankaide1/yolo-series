"""Kinematic calculations: angular velocity/acceleration, COM kinematics."""

import numpy as np


def _interpolate_nan(arr: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """Linearly interpolate NaN values, leaving gaps > max_gap as NaN."""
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


def _central_diff(values: np.ndarray, dt: float) -> np.ndarray:
    """Central difference for interior points, forward/backward for endpoints."""
    n = len(values)
    if n < 2:
        return np.zeros_like(values)
    deriv = np.zeros_like(values)
    deriv[0] = (values[1] - values[0]) / dt
    deriv[-1] = (values[-1] - values[-2]) / dt
    if n > 2:
        deriv[1:-1] = (values[2:] - values[:-2]) / (2 * dt)
    return deriv


def compute_joint_angular_kinematics(angles_over_time: list[dict], fps: float) -> dict:
    """
    Compute angular velocity and acceleration for each joint over time.

    Returns:
        {joint_name: {"cn_name": str, "angles": [...], "angular_velocity": [...], "angular_acceleration": [...]}}
    """
    if not angles_over_time or fps <= 0:
        return {}

    dt = 1.0 / fps
    joint_names = list(angles_over_time[0]["joint_angles"].keys())
    result: dict[str, dict] = {}
    for jn in joint_names:
        cn_name = angles_over_time[0]["joint_angles"][jn]["cn_name"]
        result[jn] = {"cn_name": cn_name, "angles": [], "angular_velocity": [], "angular_acceleration": []}

    for frame_data in angles_over_time:
        for jn in joint_names:
            v = frame_data["joint_angles"][jn]["value"]
            result[jn]["angles"].append(v)

    for jn in joint_names:
        angles = result[jn]["angles"]
        arr = np.array([a if a is not None else np.nan for a in angles], dtype=np.float64)
        arr = _interpolate_nan(arr, max_gap=5)
        vel = _central_diff(arr, dt)
        acc = _central_diff(vel, dt)
        result[jn]["angular_velocity"] = [float(v) if not np.isnan(v) else None for v in vel]
        result[jn]["angular_acceleration"] = [float(v) if not np.isnan(v) else None for v in acc]

    return result


def compute_com_kinematics(com_positions: list[tuple | None], fps: float) -> dict:
    """
    Compute COM velocity and acceleration over time.

    Returns:
        {"com_x": [...], "com_y": [...], "com_vx": [...], ...}
    """
    n = len(com_positions)
    if n == 0 or fps <= 0:
        return {}

    dt = 1.0 / fps
    xs = np.array([p[0] if p is not None else np.nan for p in com_positions], dtype=np.float64)
    ys = np.array([p[1] if p is not None else np.nan for p in com_positions], dtype=np.float64)

    xs = _interpolate_nan(xs, max_gap=5)
    ys = _interpolate_nan(ys, max_gap=5)

    vx = _central_diff(xs, dt)
    vy = _central_diff(ys, dt)
    ax = _central_diff(vx, dt)
    ay = _central_diff(vy, dt)

    def safe(val: float) -> float | None:
        return float(val) if not np.isnan(val) else None

    return {
        "com_x": [safe(x) for x in xs],
        "com_y": [safe(y) for y in ys],
        "com_vx": [safe(v) for v in vx],
        "com_vy": [safe(v) for v in vy],
        "com_speed": [safe(np.sqrt(vx[i]**2 + vy[i]**2)) for i in range(n)],
        "com_ax": [safe(a) for a in ax],
        "com_ay": [safe(a) for a in ay],
    }
