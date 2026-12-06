"""Monte Carlo benchmark of ITC fitting: accuracy of Kd, n and dH as a function of the Wiseman c value, design and fit mode.

Usage: python scripts/run_benchmark.py [--reps 60] [--plot-only]
"""
import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from itckit import fit, model, simulate, thermogram  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
C_VALUES = [0.3, 1, 3, 10, 30, 100, 300, 1000, 3000]
END_RATIOS = [2.0, 8.0]
NOISES = [0.2e-6, 0.8e-6]          # J per injection (about 5% and 20% of a typical early injection heat)
TRUE = dict(n=1.0, dh=-40e3)
KD_TOL = 0.3                       # a Kd within 0.3 log10 units (2-fold) counts as accurate


def task(args):
    warnings.filterwarnings("ignore")
    c, er, noise, reps, seed0 = args
    rows = []
    for r in range(reps):
        for mode in ("free_n", "fixed_n"):
            exp, h, kd = simulate.make_case(c, end_ratio=er, noise_sd_J=noise, seed=seed0 + r)
            f = fit.fit_itc(exp, h, fixed_n=None if mode == "free_n" else 1.0)
            rows.append({"c": c, "end_ratio": er, "noise_uJ": round(noise * 1e6, 3), "mode": mode, "rep": r,
                         "log10_kd_err": np.log10(f.kd / kd), "n_fit": f.n, "dh_fit_kJ": f.dh / 1000,
                         "ci_covers": bool(f.ci_kd[0] <= kd <= f.ci_kd[1]), "flagged": not f.ok,
                         "ci_log10_width": np.log10(f.ci_kd[1] / f.ci_kd[0]) if np.isfinite(f.ci_kd[0]) else np.nan})
    return pd.DataFrame(rows)


def run(reps):
    RES.mkdir(exist_ok=True)
    jobs = [(c, er, nz, reps, 1000 * i) for i, (c, er, nz) in enumerate(product(C_VALUES, END_RATIOS, NOISES))]
    with ProcessPoolExecutor() as ex:
        df = pd.concat(ex.map(task, jobs), ignore_index=True)
    df.to_csv(RES / "benchmark_replicates.csv", index=False)


def summarise():
    df = pd.read_csv(RES / "benchmark_replicates.csv")
    g = df.groupby(["noise_uJ", "end_ratio", "mode", "c"])
    s = g.apply(lambda x: pd.Series({
        "median_abs_log10_kd_err": x.log10_kd_err.abs().median(),
        "frac_kd_within_2fold": (x.log10_kd_err.abs() < KD_TOL).mean(),
        "ci95_coverage": x.ci_covers.mean(),
        "median_n_fit": x.n_fit.median(),
        "median_dh_err_kJ": (x.dh_fit_kJ - TRUE["dh"] / 1000).abs().median(),
        "frac_flagged": x.flagged.mean()}), include_groups=False).round(3)
    s.to_csv(RES / "benchmark_summary.csv")
    return df, s


def figures(df, s):
    FIG.mkdir(exist_ok=True)
    # 1. thermogram, integration, fit for c = 50
    exp, kd = model.design_for(50, end_ratio=2.0)
    t, p, ti = thermogram.simulate_thermogram(exp, kd, 1.0, -40e3, h_dilution=-0.5e3, noise_sd=1.5e-9, drift=-2e-12, seed=3)
    q = thermogram.integrate_peaks(t, p, ti)
    f = fit.fit_itc(exp, q)
    ratio = exp.totals()[0] / exp.totals()[1]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    axs[0].plot(t / 60, p * 1e6, lw=0.6); axs[0].set_xlabel("time (min)"); axs[0].set_ylabel("power (uW); exothermic = down")
    axs[0].set_title("Simulated thermogram (c = 50, 25 C)", fontsize=9)
    mol = exp.syringe_conc * exp.injection_volumes
    axs[1].plot(ratio[1:], q[1:] / mol[1:] / 1000, "o", label="integrated heats")
    axs[1].plot(ratio[1:], model.injection_heats(exp, f.kd, f.n, f.dh, f.h_dil)[1:] / mol[1:] / 1000, "-", label=f"fit: Kd {f.kd * 1e6:.2f} uM, n {f.n:.2f}, dH {f.dh / 1000:.1f} kJ/mol")
    axs[1].axhline(0, color="0.7", lw=0.5); axs[1].set_xlabel("molar ratio (ligand : macromolecule)"); axs[1].set_ylabel("kJ per mol injectant")
    axs[1].legend(fontsize=7); axs[1].set_title(f"true Kd {kd * 1e6:.2f} uM, n 1, dH -40 kJ/mol", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "01_thermogram_and_fit.png", dpi=150); plt.close(fig)

    # 2. accuracy vs c
    sub = s.loc[0.2].reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, mode in zip(axs, ("free_n", "fixed_n")):
        for er, st in ((2.0, "o-"), (8.0, "s--")):
            d = sub[(sub["mode"] == mode) & (sub.end_ratio == er)]
            ax.semilogx(d.c, d.frac_kd_within_2fold, st, label=f"final ratio {er:g}")
        ax.axvspan(5, 500, color="tab:green", alpha=0.08)
        ax.set_xlabel("Wiseman c = n [M] / Kd"); ax.set_title(f"n {'free' if mode == 'free_n' else 'fixed at 1'}", fontsize=9)
        ax.legend(fontsize=7)
    axs[0].set_ylabel("fraction of fits with Kd within 2-fold")
    fig.suptitle("Kd accuracy vs c (noise 0.2 uJ per injection, 60 replicates per point; green: textbook range c = 5-500)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "02_kd_accuracy_vs_c.png", dpi=150); plt.close(fig)

    # 3. error distribution
    d = df[(df.noise_uJ == 0.2) & (df["mode"] == "free_n") & (df.end_ratio == 2.0)]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.boxplot([d[d.c == c].log10_kd_err for c in C_VALUES], positions=range(len(C_VALUES)), showfliers=False)
    ax.set_xticks(range(len(C_VALUES)), [str(c) for c in C_VALUES]); ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("c"); ax.set_ylabel("log10(fitted Kd / true Kd)"); ax.set_title("Free-n fits, final ratio 2, noise 0.2 uJ", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "03_kd_error_distribution.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if not a.plot_only:
        run(a.reps)
    df, s = summarise()
    figures(df, s)
    print(s.loc[0.2].to_string())
