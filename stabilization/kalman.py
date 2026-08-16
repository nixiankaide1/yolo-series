"""
Kalman filter for 2D keypoint trajectory smoothing and prediction.

Implements a constant-acceleration (CA) model with 6-D state:
  [x, y, vx, vy, ax, ay]

Key features:
  - Confidence-adaptive observation noise (low conf → high R → trust prediction more)
  - Forward-backward smoothing (RTS smoother) for offline analysis
  - Per-keypoint independent filtering
"""

import numpy as np
import logging


class KalmanFilter2D:
    """
    Kalman filter with constant-acceleration model for 2D position.

    State vector: [x, y, vx, vy, ax, ay] (6D)
    Measurement:   [x, y] (2D)

    Usage:
        kf = KalmanFilter2D(dt=1/30)
        for t in range(T):
            kf.predict()
            kf.update(x, y, conf=0.85)
            smoothed_x, smoothed_y = kf.x[0], kf.x[1]
    """

    def __init__(self, dt, pos_noise=0.05, vel_noise=1.0, acc_noise=5.0,
                 base_r=50.0):
        """
        Args:
            dt: time step (1/fps)
            pos_noise: process noise for position (Q diagonal)
            vel_noise: process noise for velocity
            acc_noise: process noise for acceleration
            base_r: base observation noise variance (scaled by 1/conf)
        """
        self.dt = dt
        self.base_r = base_r

        # State: [x, y, vx, vy, ax, ay]
        self.x = np.zeros(6)

        # State transition matrix (CA model)
        self.F = np.array([
            [1, 0, dt, 0, 0.5 * dt**2, 0],
            [0, 1, 0, dt, 0, 0.5 * dt**2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ])

        # Process noise covariance Q
        # Tuned for sports motion: higher acc noise = more responsive
        q_pos = pos_noise
        q_vel = vel_noise
        q_acc = acc_noise
        self.Q = np.diag([q_pos, q_pos, q_vel, q_vel, q_acc, q_acc])

        # Measurement matrix (observe only position)
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
        ])

        # Initial covariance
        self.P = np.diag([500, 500, 100, 100, 50, 50])

        self._initialized = False

    def reset(self):
        """Reset filter state."""
        self.x = np.zeros(6)
        self.P = np.diag([500, 500, 100, 100, 50, 50])
        self._initialized = False

    def init_state(self, x, y):
        """Initialize state with first measurement."""
        self.x[0] = x
        self.x[1] = y
        self.x[2:] = 0  # zero velocity and acceleration
        self._initialized = True

    def predict(self):
        """Predict next state (time update)."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, x, y, conf=1.0):
        """
        Measurement update with confidence-weighted observation noise.

        Args:
            x, y: measured position
            conf: confidence in [0, 1]; lower → higher R → trust prediction more

        Returns:
            filtered position (x, y)
        """
        if not self._initialized:
            self.init_state(x, y)
            return self.x[0], self.x[1]

        # Confidence → observation noise
        # conf=1.0 → R=base_r, conf=0.01 → R=base_r*100
        r = self.base_r / max(conf, 0.01)
        R = np.array([[r, 0], [0, r]])

        # Measurement residual
        z = np.array([x, y])
        y_res = z - self.H @ self.x

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + R

        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # State update
        self.x = self.x + K @ y_res

        # Covariance update (Joseph form for numerical stability)
        I = np.eye(6)
        self.P = (I - K @ self.H) @ self.P @ (I - K @ self.H).T + K @ R @ K.T

        return self.x[0], self.x[1]

    def predict_only(self, n_steps=1):
        """
        Predict future state without measurement (for gap filling).

        Returns predicted positions for n_steps ahead.
        """
        pred = []
        x_saved = self.x.copy()
        P_saved = self.P.copy()

        for _ in range(n_steps):
            self.predict()
            pred.append((self.x[0], self.x[1]))

        # Restore state (prediction shouldn't modify internal state)
        self.x = x_saved
        self.P = P_saved

        return pred


def apply_kalman_to_trajectory(trajectory, confidence, fps,
                               pos_noise=0.05, vel_noise=1.0,
                               acc_noise=5.0, base_r=50.0,
                               forward_backward=True,
                               progress_callback=None):
    """
    Apply Kalman filter to full trajectory (offline, forward + optional
    RTS backward smoothing).

    For low-confidence frames, Kalman prediction fills in gaps.

    Args:
        trajectory: (T, 17, 2) ndarray — raw positions
        confidence: (T, 17) ndarray — per-keypoint confidence
        fps: frames per second
        pos_noise, vel_noise, acc_noise: process noise parameters
        base_r: base observation noise
        forward_backward: apply RTS smoother after forward pass
        progress_callback: callable(pct, message)

    Returns:
        filtered: (T, 17, 2) ndarray
    """
    T, n_kp, _ = trajectory.shape
    dt = 1.0 / max(fps, 1)
    filtered = np.full_like(trajectory, np.nan)

    for k in range(n_kp):
        kf = KalmanFilter2D(dt, pos_noise, vel_noise, acc_noise, base_r)

        # Forward pass
        forward_states = []  # (x, P) for RTS smoother
        for t in range(T):
            x, y = trajectory[t, k, 0], trajectory[t, k, 1]
            conf = confidence[t, k]

            if np.isnan(x) or np.isnan(y):
                # Missing frame — predict only
                if kf._initialized:
                    kf.predict()
                    forward_states.append((kf.x.copy(), kf.P.copy()))
                    filtered[t, k] = [kf.x[0], kf.x[1]]
                else:
                    forward_states.append(None)
                    filtered[t, k] = [np.nan, np.nan]
                continue

            kf.predict()
            fx, fy = kf.update(x, y, conf=conf)
            forward_states.append((kf.x.copy(), kf.P.copy()))
            filtered[t, k] = [fx, fy]

        # Backward RTS smoother
        if forward_backward and len(forward_states) > 1:
            # Work backwards from last valid state
            x_smooth = filtered[:, k].copy()
            P_list = [fs[1] if fs else None for fs in forward_states]

            # Find last valid index
            last_valid = T - 1
            while last_valid >= 0 and P_list[last_valid] is None:
                last_valid -= 1

            if last_valid >= 0:
                for t in range(last_valid - 1, -1, -1):
                    if forward_states[t] is None or forward_states[t + 1] is None:
                        continue

                    x_f = forward_states[t][0]
                    P_f = forward_states[t][1]
                    P_f_next = forward_states[t + 1][1]
                    x_s_next = forward_states[t + 1][0]

                    # RTS smoother gain
                    P_pred = kf.F @ P_f @ kf.F.T + kf.Q
                    try:
                        G = P_f @ kf.F.T @ np.linalg.inv(P_pred)
                        x_s = x_f + G @ (x_s_next - kf.F @ x_f)
                        x_smooth[t] = x_s[:2]
                    except np.linalg.LinAlgError:
                        pass

            filtered[:, k] = x_smooth

        if progress_callback and k % 5 == 0:
            progress_callback(k / n_kp, f"Kalman 滤波... {k}/{n_kp} 关键点")

    logging.info(
        f"Kalman 滤波完成: {n_kp} 关键点, CA模型, "
        f"{'forward-backward' if forward_backward else 'forward-only'}"
    )
    return filtered
