# Spherical Flocking: Holonomy, Polarization, and the Cost of Rotation

Python simulation and figure-generation code for the manuscript **“Spherical Flocking: Holonomy, Polarization, and the Cost of Rotation”** by Sun-Ho Choi, Dohyun Kwon, and Hyowon Seo.

The code implements the second-order spherical model, weighted parallel transport, attraction–repulsion potential, constrained numerical trajectories, Riemannian Hessians, and transverse steering. All reported configurations and trajectories are regenerated from fixed random seeds.

## Requirements

- Python 3.13 (tested with Python 3.13.5)
- NumPy, SciPy, and Matplotlib (tested versions in `requirements.txt`)

```bash
python -m pip install -r requirements.txt
```

## Reproduce the experiments

```bash
python figure_generation.py --mode full --out results_full
```

The full run reproduces the seven figures in the manuscript and writes PDF, PNG, EPS, CSV diagnostic files, and `summary.json` into `results_full/`. It also computes the numerical-accuracy table and the spectral checks. The complete run can take several minutes.

For a subset of experiments:

```bash
python figure_generation.py --mode quick --only holonomy steering --out results_quick
python figure_generation.py --mode full --only settling --out results_settling
```

Supported groups: `accuracy`, `verification`, `regimes`, `holonomy`, `polarization`, `threshold`, `settling`, `steering`, `linearization`. The `quick` option reduces sampling or integration intervals; use `full` to reproduce manuscript values.

## Figures and data

| Manuscript | Generated figure | Numerical data |
|---|---|---|
| Section 7.2, Fig. 1: asymptotic regimes | `Fig1_asymptotic_regimes.pdf` | `Fig1_regimes.csv` |
| Section 7.3, Fig. 2: holonomy damping | `Fig2_holonomy_spectral_gap.pdf` | `Fig2_holonomy.csv` |
| Section 7.4, Fig. 3: polarization | `Fig3_polarization_bounds.pdf` | `Fig3_optimization.csv` |
| Section 7.4, Fig. 4: tetrahedral threshold | `Fig4b_threshold_dynamics.pdf` | `Fig4b_dynamics.csv` |
| Section 7.5, Fig. 5: exponential settling | `Fig5_exponential_settling.pdf` | `Fig5_relaxation.csv` |
| Section 7.6, Fig. 6: propulsion vs. steering | `Fig6a_propulsion_vs_steering.pdf` | `Fig6a_steering_dynamics.csv` |
| Section 7.6, Fig. 7: steering cost | `Fig6b_steering_cost.pdf` | `Fig6b_steering_cost.csv` |

The `figures/` directory provides the figure outputs used for this manuscript. The `data/` directory contains the associated simulation and verification data.

Additional CSV files:

- `Table1_accuracy.csv`, `Table1_accuracy_details.csv`: integrated energy residuals and step-refinement comparisons.
- `TableS1_appendix_spectra.csv`: floating-point comparisons with the exact spectra in Appendix A.
- `Fig4a_spectra.csv`: conformal Hessian eigenvalues across the stability threshold; no additional figure is used in the manuscript.
- `summary.json`: experiment parameters and summary statistics.

## Full position–velocity linearization (Section 7.4)

To reproduce the full tangent-space Jacobian spectrum at the **same six-agent, beta=0.30, seeded local-minimum candidate** used for Figure 5:

```bash
python figure_generation.py --mode full --only linearization --out results_linearization
```

The code forms the 4N-by-4N Jacobian `J = [[0, I], [-N H, -D]]`, using the existing tangent Hessian `H` and alignment damping matrix `D`. It writes `TableS2_linearization_eigenvalues.csv` (all 24 complex eigenvalues) and `summary.json` (configuration seed, force residual, finite-difference force-Jacobian discrepancy, rotational nullity, dominant nonzero eigenvalue, and linearized decay rate). It also checks the three rotational zero modes and that the dominant eigenvalue agrees to the reported precision with `-0.04742 +/- 0.04257i`. This is a numerical check at a stationary formation, not a general nonlinear stability proof or a computation for rotating relative equilibria.

## Numerical methods

- DOP853 time integration with relative tolerance `2e-12` and absolute tolerance `2e-14`.
- Unit-sphere normalization and tangent-velocity projection during vector-field evaluation and diagnostic evaluation.
- Polynomial weighted transport, including antipodal configurations.
- L-BFGS-B with tangent Newton refinement for candidate minimizing formations.
- Riemannian Hessian evaluation and removal of common-rotation zero modes.

The 80 optimization runs in Figure 3 represent 80 screened candidates, **not** necessarily 80 distinct local minima. Stability screening is numerical, not a computer-assisted proof.

Figure 5 reports the three rotation-orbit distances, and the first trial's maximum speed and terminal-orientation error. The empirical decay rates use 1.2-time-unit maxima of `d_O(t) + v_max(t)`, with fitting window `31.2 < t < 168`.

Figure 7 computes the RMS of the component of steering acceleration orthogonal to the **actual simulated velocity**.

PDF is the preferred vector figure format; EPS is also generated, although PostScript does not preserve transparency.

## Citation

Please cite the accompanying manuscript. Author metadata are included in `CITATION.cff`. A journal citation or DOI can be added after publication.
