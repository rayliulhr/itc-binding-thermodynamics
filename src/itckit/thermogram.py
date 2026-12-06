"""Raw ITC thermogram: simulate the power trace and integrate it back to injection heats."""
from __future__ import annotations

import numpy as np

from .model import Experiment, injection_heats


def simulate_thermogram(exp: Experiment, kd: float, n: float, dh: float, h_dilution: float = 0.0, spacing: float = 150.0,
                        t_pre: float = 60.0, dt: float = 1.0, tau: float = 8.0, noise_sd: float = 0.0, drift: float = 0.0,
                        seed: int = 0):
    """Return (t in s, power in W, injection start times in s).

    Each injection releases heat q_i (J, negative = exothermic) that reaches the sensor with the instrument response
    time tau: P(t) = (q_i / tau) exp(-(t - t_i) / tau), so an exothermic injection is a downward peak. Linear drift
    (W/s) and Gaussian baseline noise (W) are added.
    """
    rng = np.random.default_rng(seed)
    q = injection_heats(exp, kd, n, dh, h_dilution)
    t_inj = t_pre + spacing * np.arange(exp.n_inj)
    t = np.arange(0.0, t_pre + spacing * exp.n_inj + 1e-9, dt)
    p = np.zeros_like(t)
    for ti, qi in zip(t_inj, q):
        m = t >= ti
        p[m] += qi / tau * np.exp(-(t[m] - ti) / tau)
    p = p + drift * (t - t[0]) + rng.normal(0.0, noise_sd, len(t))
    return t, p, t_inj


def integrate_peaks(t, p, t_inj, spacing: float = 150.0, baseline_pts: int = 20) -> np.ndarray:
    """Integrate each injection peak over its spacing window after subtracting a linear baseline drawn between the mean
    of the last `baseline_pts` points before the injection and the last `baseline_pts` points of the window."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    out = []
    for ti in t_inj:
        pre = p[(t < ti)][-baseline_pts:]
        win = (t >= ti) & (t < ti + spacing)
        tw, pw = t[win], p[win]
        b0 = pre.mean() if len(pre) else pw[-baseline_pts:].mean()
        b1 = pw[-baseline_pts:].mean()
        base = b0 + (b1 - b0) * (tw - ti) / spacing
        out.append(np.trapezoid(pw - base, tw))
    return np.array(out)
