# itckit: isothermal titration calorimetry (ITC) fitting and experimental design, benchmarked by Monte Carlo against known Kd, n and dH

**[Try the interactive demo on Hugging Face](https://huggingface.co/spaces/rayliulhr/assay-signal-lab?project=itc-binding-thermodynamics).** Change the c-value to see how often simulated fits recover the known affinity within a factor of two. [Project entry on my website](https://hongruiliu.org/code.html#project-itc-binding-thermodynamics)

Isothermal titration calorimetry gives K_d, stoichiometry (n) and enthalpy (dH) of a binding reaction in one experiment, and with them dG and the entropic term. Whether those numbers are trustworthy depends on the **Wiseman c value** (c = n [M] / K_d) and on the titration design, not only on the fit. `itckit` is a small tested Python library that:

1. models a one-set-of-sites titration exactly (quadratic solution with the cell-volume displacement correction used by MicroCal Origin);
2. simulates raw thermograms (response-time-broadened peaks, drift, noise) and integrates them back to injection heats;
3. fits K_d, n, dH and a dilution offset with multi-start least squares, standard errors, a 95% K_d interval and QC flags;
4. benchmarks the fit across c values, ligand excess and noise to show **when ITC can and cannot determine K_d**.

![Thermogram and fit](figures/01_thermogram_and_fit.png)

## Question

Over what range of c does a single titration return an accurate K_d, how much does a ligand-excess design or a fixed stoichiometry help at low c, and how reliable are the reported confidence intervals?

## Data

Simulated, so that the true parameters are known. No experimental data are included.

| Setting | Value |
|---|---|
| Instrument | 200 uL cell, one 0.4 uL injection (discarded) then 19 x 2 uL, 25 C, 150 s spacing, 8 s response time |
| Reaction | 1:1, n = 1, dH = -40 kJ/mol, constant dilution heat -0.5 kJ/mol of injectant |
| Macromolecule | 10 uM in the cell; K_d set to give the target c (c = 0.3 means K_d = 33 uM, c = 3000 means K_d = 3.3 nM) |
| Ligand in syringe | set so that the final ligand:macromolecule ratio is 2 (standard) or 8 (excess) |
| Noise | Gaussian, 0.2 or 0.8 uJ per injection (about 5% and 20% of an early injection heat at c >= 30) |
| Grid | 9 c values (0.3-3000) x 2 designs x 2 noise levels x 2 fit modes x 60 replicates = 4,320 fits |

## Methods

- **Model** (`model.py`): [XM] from the exact quadratic in total macromolecule and ligand; total concentrations after each injection from the displacement model; injection heat dQ_i = Q_i + (dV_i / 2 V0)(Q_i + Q_{i-1}) - Q_{i-1} plus the dilution term (Wiseman et al. 1989).
- **Thermogram** (`thermogram.py`): P(t) = (q / tau) exp(-(t - t_i) / tau) per injection, linear drift and Gaussian noise; peak integration over each 150 s window with a two-point linear baseline.
- **Fit** (`fit.py`): least squares on log10 K_d, dH, n (or fixed n) and a dilution offset, 6 starts, bounds 10 pM-100 mM, residuals in uJ, standard errors from the Jacobian, 95% interval on log10 K_d, flags for c > 1000, c < 1 with free n, K_d at a bound or poorly determined.
- **Benchmark** (`scripts/run_benchmark.py`): accuracy criterion is a fitted K_d within 2-fold (0.3 log10 units) of the truth; also CI coverage and dH error. Runs in about 20 s on 8 cores.

## Results

![Accuracy vs c](figures/02_kd_accuracy_vs_c.png)

Fraction of fits with K_d within 2-fold, noise 0.2 uJ ([results/benchmark_summary.csv](results/benchmark_summary.csv)):

| c | 0.3 | 1 | 3 | 10 | 30 | 100 | 300 | 1000 | 3000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ratio 2, n free | 0.10 | 0.23 | 0.82 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 0.93 |
| ratio 8, n free | 0.77 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.67 | 0.33 |
| ratio 8, n fixed at 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.63 | 0.37 |

At noise 0.8 uJ with the standard design the same fraction never exceeds 0.68, and the best condition is c = 10-30 with ligand excess (0.98).

**Findings**

1. **K_d is well determined for c of roughly 10-1000 with a standard design** (median error 0.05-0.07 log10 units, i.e. 12-17%; dH error about 1 kJ/mol at c = 30 and under 0.7 kJ/mol from c = 100). This agrees with the classical window (Wiseman c of about 5-500 or wider).
2. **Low c needs ligand excess.** With a final ratio of 2 and free n, only 10% of c = 0.3 and 23% of c = 1 fits are accurate; a final ratio of 8 raises these to 77% and 100%, and fixing n = 1 (if the stoichiometry is known independently) to 100% and 100%. A shallow titration does not contain the plateau that separates n, dH and K_d.
3. **High c cannot be rescued by more ligand.** Above c of about 1000 the transition is a step and K_d is a lower bound; accuracy falls off sharply, and an excess design is worse because only the first one or two injections cross the transition (33% at c = 3000 with ratio 8). The fit flags c > 1000 explicitly.
4. **The reported 95% interval is slightly optimistic** (median coverage 94%, range 73-100%; worst at c <= 0.3 where the Jacobian approximation is poor). For low-c data, a profile likelihood or bootstrap interval is preferable.
5. **Raw-trace processing is not the bottleneck.** Peak integration recovers injection heats to within 0.5 uJ and is independent of the response time at the 2% level (tests).

![Error distribution](figures/03_kd_error_distribution.png)

**Limitations.** One reaction type (1:1, single set of sites, exothermic) and one instrument geometry were simulated; competitive binding, two-site models, ligand dimerisation, heats of protonation and baseline artefacts were not. Noise is Gaussian and constant per injection. The tool has not been validated on experimental data, and the benchmark describes fitting performance, not any measured system.

## Repository layout

```
src/itckit/model.py       exact binding model, displacement correction, designs for a target c, dG/-TdS
src/itckit/thermogram.py  thermogram simulation and peak integration
src/itckit/fit.py         multi-start fit with SEs, CI and QC flags
src/itckit/simulate.py    noisy injection heats with ground truth
scripts/run_benchmark.py  Monte Carlo benchmark -> results/, figures/
notebooks/ITC_walkthrough.ipynb   executed walkthrough
tests/test_itckit.py      17 tests
```

## Reproduce

```bash
git clone https://github.com/rayliulhr/itc-binding-thermodynamics && cd itc-binding-thermodynamics
pip install -r requirements.txt        # or: conda env create -f environment.yml
pytest -q
python scripts/run_benchmark.py        # --reps 60 by default
jupyter nbconvert --to notebook --execute --inplace notebooks/ITC_walkthrough.ipynb
```

## References

- Wiseman T, Williston S, Brandts JF, Lin LN. Rapid measurement of binding constants and heats of binding using a new titration calorimeter. *Anal Biochem* 1989;179:131-137.
- Turnbull WB, Daranas AH. On the value of c: can low affinity systems be studied by isothermal titration calorimetry? *J Am Chem Soc* 2003;125:14859-14866.
- Freire E, Mayorga OL, Straume M. Isothermal titration calorimetry. *Anal Chem* 1990;62:950A-959A.
- Houtman JCD et al. Studying multisite binary and ternary protein interactions by global analysis of isothermal titration calorimetry data in SEDPHAT. *Protein Sci* 2007;16:30-42.

License: MIT. Author: Hongrui Liu ([LinkedIn](https://www.linkedin.com/in/hiddenstoriesatthebench/))
