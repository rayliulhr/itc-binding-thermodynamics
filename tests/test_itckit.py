import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from itckit import fit, model, simulate, thermogram  # noqa: E402

warnings.filterwarnings("ignore")


def test_complex_conc_quadratic_limits():
    # tight binding: bound = limiting reagent; no ligand -> none bound
    assert model.complex_conc(10e-6, 5e-6, 1.0, 1e-12) == pytest.approx(5e-6, rel=1e-5)
    assert model.complex_conc(10e-6, 0.0, 1.0, 1e-6) == 0.0
    # weak binding, ligand in vast excess of Kd: [XM] ~ n Mt Xt / (Kd + Xt) (hyperbola)
    mt, xt, kd = 1e-9, 1e-3, 1e-4
    assert model.complex_conc(mt, xt, 1.0, kd) == pytest.approx(mt * xt / (kd + xt), rel=1e-3)


def test_complex_conc_satisfies_mass_action():
    mt, xt, n, kd = 8e-6, 12e-6, 2.0, 3e-6
    xm = model.complex_conc(mt, xt, n, kd)
    assert (n * mt - xm) * (xt - xm) / xm == pytest.approx(kd, rel=1e-9)


def test_totals_follow_displacement_model():
    exp = model.Experiment(injection_volumes=np.full(10, 2e-6))
    xt, mt = exp.totals()
    keep = (1 - 2e-6 / 200e-6) ** np.arange(1, 11)
    assert np.allclose(mt, exp.cell_conc * keep) and np.allclose(xt, exp.syringe_conc * (1 - keep))


def test_design_for_hits_target_c_and_final_ratio():
    exp, kd = model.design_for(50, cell_conc=10e-6, n=1.0, end_ratio=2.0)
    assert model.wiseman_c(1.0, exp.cell_conc, kd) == pytest.approx(50)
    assert exp.molar_ratio_end() == pytest.approx(2.0)


def test_injection_heats_saturate_at_equivalence():
    exp, kd = model.design_for(1000, end_ratio=3.0)
    q = model.injection_heats(exp, kd, 1.0, -40e3)
    assert np.all(q < 1e-9)                                 # exothermic (tiny positive tail from displacement correction)
    # tight binding: early injections release dH x moles of ligand injected
    mol = exp.syringe_conc * exp.injection_volumes
    assert q[3] / mol[3] == pytest.approx(-40e3, rel=0.05)
    # after the equivalence point (ratio 1) the heat falls to ~0
    xt, mt = exp.totals()
    post = (xt / mt) > 1.5
    assert np.all(np.abs(q[post]) < 0.05 * np.abs(q[3]))


def test_heat_sum_equals_cumulative_heat_when_displacement_is_negligible():
    exp, _ = model.design_for(100, end_ratio=2.0)
    big = model.Experiment(cell_conc=exp.cell_conc, syringe_conc=exp.syringe_conc, cell_volume=1.0,
                           injection_volumes=exp.injection_volumes)
    kd = 1e-7
    q = model.injection_heats(big, kd, 1.0, -40e3)
    assert q.sum() == pytest.approx(model.cumulative_heat(big, kd, 1.0, -40e3)[-1], rel=1e-3)


def test_displacement_correction_increases_measured_heat():
    # heat leaving with the displaced volume was released in the cell before it left, so sum(dQ) >= Q_final
    exp, kd = model.design_for(100, end_ratio=2.0)
    assert -model.injection_heats(exp, kd, 1.0, -40e3).sum() > -model.cumulative_heat(exp, kd, 1.0, -40e3)[-1]


def test_dilution_offset_is_per_mole_injectant():
    exp, kd = model.design_for(20)
    base = model.injection_heats(exp, kd, 1.0, -30e3)
    off = model.injection_heats(exp, kd, 1.0, -30e3, h_dilution=-1e3)
    mol = exp.syringe_conc * exp.injection_volumes
    assert np.allclose(off - base, -1e3 * mol)


def test_thermodynamics_identity():
    t = model.thermodynamics(1e-6, -40e3)
    assert t["dG"] == pytest.approx(-34.2, abs=0.1)         # RT ln(1 uM) at 25 C
    assert t["dG"] == pytest.approx(t["dH"] + t["minus_TdS"])


def test_noise_free_fit_recovers_parameters_exactly():
    exp, kd = model.design_for(30, end_ratio=2.0)
    h = model.injection_heats(exp, kd, 1.2, -25e3, -0.3e3)
    f = fit.fit_itc(exp, h)
    assert f.kd == pytest.approx(kd, rel=1e-3) and f.n == pytest.approx(1.2, rel=1e-3)
    assert f.dh == pytest.approx(-25e3, rel=1e-3) and f.h_dil == pytest.approx(-0.3e3, rel=1e-2)


def test_noisy_fit_is_within_error_and_ci_contains_truth_at_good_c():
    hits, errs = 0, []
    for s in range(30):
        exp, h, kd = simulate.make_case(50, end_ratio=2.0, seed=s)
        f = fit.fit_itc(exp, h)
        errs.append(abs(np.log10(f.kd / kd)))
        hits += f.ci_kd[0] <= kd <= f.ci_kd[1]
    assert np.median(errs) < 0.1
    assert hits >= 24                                       # about 95% nominal coverage


def test_fixed_n_helps_at_low_c_with_ligand_excess():
    def med_err(fixed):
        e = []
        for s in range(25):
            exp, h, kd = simulate.make_case(1, end_ratio=8.0, seed=s)
            e.append(abs(np.log10(fit.fit_itc(exp, h, fixed_n=fixed).kd / kd)))
        return np.median(e)
    assert med_err(1.0) <= med_err(None) + 0.01


def test_flags_for_out_of_range_c():
    exp, kd = model.design_for(5000, end_ratio=2.0)
    rng = np.random.default_rng(0)
    h = model.injection_heats(exp, kd, 1.0, -40e3) + rng.normal(0, 0.2e-6, exp.n_inj)
    f = fit.fit_itc(exp, h)
    assert any("c > 1000" in x for x in f.flags) or not f.ok
    exp2, kd2 = model.design_for(0.2, end_ratio=2.0)
    f2 = fit.fit_itc(exp2, model.injection_heats(exp2, kd2, 1.0, -40e3) + rng.normal(0, 0.2e-6, exp2.n_inj))
    assert not f2.ok


def test_thermogram_integration_recovers_injection_heats():
    exp, kd = model.design_for(50)
    t, p, ti = thermogram.simulate_thermogram(exp, kd, 1.0, -40e3, h_dilution=-0.5e3, noise_sd=1e-9, drift=1e-12, seed=1)
    q = thermogram.integrate_peaks(t, p, ti)
    true = model.injection_heats(exp, kd, 1.0, -40e3, -0.5e3)
    assert np.max(np.abs(q - true)) < 0.5e-6                # < 0.5 uJ absolute error per injection
    assert np.corrcoef(q, true)[0, 1] > 0.999


def test_thermogram_to_fit_pipeline():
    exp, kd = model.design_for(50)
    t, p, ti = thermogram.simulate_thermogram(exp, kd, 1.0, -40e3, h_dilution=-0.5e3, noise_sd=1e-9, seed=2)
    f = fit.fit_itc(exp, thermogram.integrate_peaks(t, p, ti))
    assert f.kd == pytest.approx(kd, rel=0.15) and f.dh == pytest.approx(-40e3, rel=0.05)


def test_peak_area_independent_of_response_time():
    exp, kd = model.design_for(50)
    a = thermogram.integrate_peaks(*thermogram.simulate_thermogram(exp, kd, 1.0, -40e3, tau=4.0)[:2], thermogram.simulate_thermogram(exp, kd, 1.0, -40e3)[2])
    b = thermogram.integrate_peaks(*thermogram.simulate_thermogram(exp, kd, 1.0, -40e3, tau=12.0)[:2], thermogram.simulate_thermogram(exp, kd, 1.0, -40e3)[2])
    assert np.allclose(a, b, rtol=0.02, atol=1e-8)


def test_benchmark_shows_c_window_and_design_effect():
    s = pd.read_csv(ROOT / "results" / "benchmark_summary.csv")
    s = s[(s.noise_uJ == 0.2) & (s["mode"] == "free_n")]
    mid = s[(s.end_ratio == 2.0) & (s.c.between(10, 300))]
    assert (mid.frac_kd_within_2fold > 0.9).all()
    low2 = s[(s.end_ratio == 2.0) & (s.c == 0.3)].frac_kd_within_2fold.iloc[0]
    low8 = s[(s.end_ratio == 8.0) & (s.c == 0.3)].frac_kd_within_2fold.iloc[0]
    assert low8 > low2 + 0.3
