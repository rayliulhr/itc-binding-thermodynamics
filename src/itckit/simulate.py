"""Noisy injection-heat data with known ground truth."""
from __future__ import annotations

import numpy as np

from .model import Experiment, design_for, injection_heats


def noisy_heats(exp: Experiment, kd, n, dh, noise_sd_J, rng, h_dilution=-0.5e3):
    """Injection heats with additive Gaussian noise (J, per injection) and a small constant dilution heat (J/mol injectant)."""
    q = injection_heats(exp, kd, n, dh, h_dilution)
    return q + rng.normal(0.0, noise_sd_J, len(q))


def make_case(c: float, cell_conc: float = 10e-6, n: float = 1.0, dh: float = -40e3, end_ratio: float = 2.0,
              noise_sd_J: float = 0.2e-6, seed: int = 0, h_dilution: float = -0.5e3):
    """Simulated titration at Wiseman c. Returns (experiment, heats, true Kd)."""
    rng = np.random.default_rng(seed)
    exp, kd = design_for(c, cell_conc, n, end_ratio)
    return exp, noisy_heats(exp, kd, n, dh, noise_sd_J, rng, h_dilution), kd
