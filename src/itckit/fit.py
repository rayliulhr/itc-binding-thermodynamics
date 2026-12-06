"""Least-squares fit of ITC injection heats: Kd, stoichiometry n, enthalpy and a constant dilution offset."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .model import Experiment, injection_heats, thermodynamics, wiseman_c

LOG_KD_BOUNDS = (-11.0, -1.0)     # Kd between 10 pM and 100 mM


@dataclass
class ItcFit:
    kd: float
    n: float
    dh: float                  # J/mol
    h_dil: float               # J/mol injectant
    se_log10_kd: float
    se_n: float
    se_dh: float
    ci_kd: tuple               # 95% interval from the Jacobian on log10(Kd)
    rms: float
    ok: bool
    flags: list
    c_value: float
    n_fixed: bool

    def thermo(self, T=298.15):
        return thermodynamics(self.kd, self.dh, T)


def fit_itc(exp: Experiment, heats, skip: int = 1, fixed_n: float | None = None, fit_offset: bool = True) -> ItcFit:
    """Fit measured injection heats (J). skip: leading injections excluded (default 1: the small first injection).

    fixed_n: fix the stoichiometry (e.g. 1.0) when the transition is too shallow (low c) to determine it.
    """
    heats = np.asarray(heats, float)
    idx = np.arange(skip, exp.n_inj)
    y = heats[idx]

    def unpack(p):
        log_kd, dh_kj = p[0], p[1]
        k = 2
        n = p[k] if fixed_n is None else fixed_n
        k += fixed_n is None
        h0 = p[k] * 1000.0 if fit_offset else 0.0
        return 10.0 ** log_kd, n, dh_kj * 1000.0, h0

    def resid(p):
        kd, n, dh, h0 = unpack(p)
        return (injection_heats(exp, kd, n, dh, h0)[idx] - y) * 1e6   # residuals in uJ keep the solver tolerances meaningful

    ligand_mol = exp.syringe_conc * exp.injection_volumes[idx]
    dh_guess = float(np.median(y[: max(2, len(y) // 5)] / ligand_mol[: max(2, len(y) // 5)])) / 1000.0
    lo = [LOG_KD_BOUNDS[0], -2000.0] + ([0.05] if fixed_n is None else []) + ([-100.0] if fit_offset else [])
    hi = [LOG_KD_BOUNDS[1], 2000.0] + ([20.0] if fixed_n is None else []) + ([100.0] if fit_offset else [])
    best = None
    starts_kd = np.log10(exp.cell_conc) + np.array([-3.0, -1.0, 1.0])
    for s_kd in starts_kd:
        for s_n in ([0.7, 1.5] if fixed_n is None else [None]):
            p0 = [np.clip(s_kd, *LOG_KD_BOUNDS), dh_guess] + ([s_n] if fixed_n is None else []) + ([0.0] if fit_offset else [])
            p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            try:
                r = least_squares(resid, p0, bounds=(lo, hi), x_scale=[1.0, 10.0] + ([0.5] if fixed_n is None else []) + ([1.0] if fit_offset else []))
            except Exception:  # pragma: no cover
                continue
            if best is None or r.cost < best.cost:
                best = r
    r = best
    dof = max(1, len(y) - len(r.x))
    s2 = 2 * r.cost / dof
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * s2
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(len(r.x), np.nan)
    kd, n, dh, h0 = unpack(r.x)
    j = 2 if fixed_n is None else None
    ci = (10 ** (r.x[0] - 1.96 * se[0]), 10 ** (min(r.x[0] + 1.96 * se[0], 3.0))) if np.isfinite(se[0]) else (np.nan, np.nan)
    c = wiseman_c(n, exp.cell_conc, kd)
    flags = []
    if r.x[0] < LOG_KD_BOUNDS[0] + 0.05 or r.x[0] > LOG_KD_BOUNDS[1] - 0.05:
        flags.append("Kd at bound")
    if c > 1000:
        flags.append("c > 1000: Kd not determinable (only a lower bound on affinity)")
    if c < 1 and fixed_n is None:
        flags.append("c < 1: n and Kd are strongly correlated; fix n or increase ligand excess")
    if not np.isfinite(se[0]) or se[0] > 0.5:
        flags.append("Kd poorly determined (SE of log10 Kd > 0.5)")
    ok = not flags
    return ItcFit(kd, n, dh, h0, float(se[0]), float(se[j]) if j is not None else 0.0, float(se[1]) * 1000.0, ci,
                  float(np.sqrt(np.mean(r.fun ** 2))) * 1e-6, ok, flags, c, fixed_n is not None)
