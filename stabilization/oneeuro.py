"""
OneEuro adaptive low-pass filter.

Based on: Casiez, Roussel, Vogel (CHI 2012)
"A 1€ Filter: A Simple Speed-Based Low-Pass Filter for Noisy Input
in Interactive Systems"

The filter adapts its cutoff frequency based on signal velocity:
  - Slow movements → low cutoff → heavy smoothing
  - Fast movements → high cutoff → preserves detail
"""

import numpy as np
import logging


class OneEuroFilter:
    """
    Adaptive one-euro filter for 1D or 2D signal smoothing.

    Usage:
        f = OneEuroFilter(freq=30, min_cutoff=0.8, beta=0.4)
        for t in range(T):
            smoothed[t] = f(x[t])

    For confidence-adaptive filtering, pass per-frame beta.
    """

    def __init__(self, freq, min_cutoff=0.8, beta=0.4, d_cutoff=1.0):
        """
        Args:
            freq: sampling rate (Hz), typically video FPS
            min_cutoff: minimum cutoff frequency (Hz) — lower = more smoothing
            beta: speed coefficient — higher = more responsive to fast motion
            d_cutoff: derivative cutoff (Hz) — for smoothing velocity estimate
        """
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        # State
        self.x_prev = None
        self.dx_prev = None
        self._initialized = False

    def _alpha(self, cutoff):
        """Compute smoothing factor from cutoff frequency."""
        tau = 1.0 / (2.0 * np.pi * max(cutoff, 1e-10))
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def reset(self):
        """Reset filter state."""
        self.x_prev = None
        self.dx_prev = None
        self._initialized = False

    def __call__(self, x, beta=None):
        """
        Filter a single value.

        Args:
            x: float — current raw value
            beta: optional override for speed coefficient
                  (use lower beta for low-confidence frames)

        Returns:
            smoothed value
        """
        if not self._initialized:
            self.x_prev = x
            self.dx_prev = 0.0
            self._initialized = True
            return x

        b = beta if beta is not None else self.beta

        # Estimate derivative (velocity)
        dx = (x - self.x_prev) * self.freq
        dx_alpha = self._alpha(self.d_cutoff)
        dx_hat = dx_alpha * dx + (1.0 - dx_alpha) * self.dx_prev

        # Adaptive cutoff based on velocity magnitude
        cutoff = self.min_cutoff + b * abs(dx_hat)

        # Apply low-pass
        alpha = self._alpha(cutoff)
        x_hat = alpha * x + (1.0 - alpha) * self.x_prev

        # Update state
        self.x_prev = x_hat
        self.dx_prev = dx_hat

        return x_hat


class OneEuroFilter2D:
    """2D wrapper — independent x/y filters with shared velocity."""

    def __init__(self, freq, min_cutoff=0.8, beta=0.4, d_cutoff=1.0):
        self.fx = OneEuroFilter(freq, min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter(freq, min_cutoff, beta, d_cutoff)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x, y, beta=None):
        return self.fx(x, beta), self.fy(y, beta)


def apply_oneeuro_to_trajectory(trajectory, fps,
                                min_cutoff=0.8, beta=0.4,
                                confidence=None,
                                conf_beta_min=0.2, conf_beta_max=0.6,
                                progress_callback=None):
    """
    Apply OneEuro filter to a full trajectory (offline, forward pass only).

    Args:
        trajectory: (T, 17, 2) ndarray
        fps: frames per second
        min_cutoff: base min cutoff frequency (Hz)
        beta: base speed coefficient
        confidence: (T, 17) ndarray — optional, for adaptive beta
        conf_beta_min: beta for high-confidence keypoints
        conf_beta_max: beta for low-confidence keypoints

    Returns:
        smoothed: (T, 17, 2) ndarray
    """
    T, n_kp, _ = trajectory.shape
    smoothed = trajectory.copy()

    for k in range(n_kp):
        f = OneEuroFilter2D(freq=fps, min_cutoff=min_cutoff, beta=beta)

        for t in range(T):
            x, y = trajectory[t, k, 0], trajectory[t, k, 1]

            if np.isnan(x) or np.isnan(y):
                # Skip NaN frames — filter state reset
                f.reset()
                smoothed[t, k] = [np.nan, np.nan]
                continue

            # Adaptive beta based on confidence
            if confidence is not None:
                conf = confidence[t, k]
                # Low conf → higher beta → more smoothing
                adaptive_beta = conf_beta_max - (conf_beta_max - conf_beta_min) * conf
            else:
                adaptive_beta = None

            sx, sy = f(x, y, beta=adaptive_beta)
            smoothed[t, k] = [sx, sy]

        if progress_callback and k % 5 == 0:
            progress_callback(k / n_kp, f"OneEuro 滤波... {k}/{n_kp} 关键点")

    logging.info(
        f"OneEuro 滤波完成: {n_kp} 关键点，FPS={fps}, "
        f"fc_min={min_cutoff}Hz, beta={beta}"
    )
    return smoothed
