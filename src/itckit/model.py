"""One-set-of-identical-sites ITC binding model (Wiseman et al. 1989) with cell-volume displacement.

Units: concentrations in mol/L, volumes in L, heats in J, enthalpy in J/mol, temperature in K.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

R = 8.314462618  # J / mol / K


@dataclass
class Experiment:
    """Experimental design. Defaults resemble a small-volume instrument (200 uL cell, 19 x 2 uL, 25 C, first 0.4 uL injection)."""
    cell_conc: float = 10e-6          # macromolecule in the cell, M
    syringe_conc: float = 105e-6      # ligand in the syringe, M
    cell_volume: float = 200e-6       # L
    injection_volumes: np.ndarray = field(default_factory=lambda: np.r_[0.4e-6, np.full(19, 2.0e-6)])
    temperature: float = 298.15

    @property
    def n_inj(self) -> int:
        return len(self.injection_volumes)

    def molar_ratio_end(self, n: float = 1.0) -> float:
        xt, mt = self.totals()
        return float(xt[-1] / (n * mt[-1]))

    def totals(self):
        """Total ligand and macromolecule concentration in the cell after each injection (displacement model)."""
        keep = np.cumprod(1.0 - self.injection_volumes / self.cell_volume)
        return self.syringe_conc * (1.0 - keep), self.cell_conc * keep


def design_for(c: float, cell_conc: float = 10e-6, n: float = 1.0, end_ratio: float = 2.0, **kw) -> tuple[Experiment, float]:
    """Experiment and true Kd for a target Wiseman c value (c = n [M] / Kd) at the given macromolecule concentration.

    The syringe concentration is set so that the final ligand:macromolecule ratio is end_ratio.
    Returns (experiment, kd).
    """
    base = Experiment(cell_conc=cell_conc, **kw)
    r1 = base.molar_ratio_end(n) / base.syringe_conc
    base.syringe_conc = end_ratio / r1
    return base, n * cell_conc / c


def wiseman_c(n: float, cell_conc: float, kd: float) -> float:
    return n * cell_conc / kd


def complex_conc(mt, xt, n, kd):
    """Concentration of bound sites [XM] from the exact quadratic (total macromolecule mt, total ligand xt)."""
    s = n * mt + xt + kd
    return (s - np.sqrt(np.maximum(s * s - 4.0 * n * mt * xt, 0.0))) / 2.0


def cumulative_heat(exp: Experiment, kd: float, n: float, dh: float) -> np.ndarray:
    """Heat Q_i (J) released in the cell volume after injection i (Q_0 = 0 is not included)."""
    xt, mt = exp.totals()
    return dh * exp.cell_volume * complex_conc(mt, xt, n, kd)


def injection_heats(exp: Experiment, kd: float, n: float, dh: float, h_dilution: float = 0.0) -> np.ndarray:
    """Heat (J) measured for each injection, with the displaced-volume correction of Wiseman / MicroCal Origin:

        dQ_i = Q_i + (dV_i / 2 V0) (Q_i + Q_{i-1}) - Q_{i-1}

    plus h_dilution (J per mol of injected ligand), a constant heat of dilution/mixing.
    """
    q = cumulative_heat(exp, kd, n, dh)
    q_prev = np.r_[0.0, q[:-1]]
    d = exp.injection_volumes / exp.cell_volume
    dq = q + 0.5 * d * (q + q_prev) - q_prev
    return dq + h_dilution * exp.syringe_conc * exp.injection_volumes


def thermodynamics(kd: float, dh: float, temperature: float = 298.15) -> dict:
    """dG = RT ln Kd, -T dS = dG - dH (all in kJ/mol)."""
    dg = R * temperature * np.log(kd) / 1000.0
    return {"dG": dg, "dH": dh / 1000.0, "minus_TdS": dg - dh / 1000.0}
