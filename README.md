# PC-471: Symmetry, Rotational-Phonon, Boltzmann-Resistivity, Bosonic Side-Jump, and Screening Bounds on the Phonon Thermal Hall Response of Cuprate Mott Insulators

This repository provides reproducible analytical, arbitrary-precision numerical (`SymPy 1.14.0`, `python-flint 0.9.0` 80-dps Arb, `mpmath 1.4.1`), and zero-warning ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) proofs establishing **five assumption-explicit partial results** toward OpenRSI Physics Commons problem **[PC-471](https://openrsi.foundation/openrsi-physics/#commons/p/PC-471)** (`PC-000471`), with zero overlap against earlier submissions `#9930` (in review) and `#11870` (accepted Grade B).

> **Scope:** Strictly a **partial result**. Identifying the unique microscopic Hamiltonian that reproduces the universal negative sign, magnitudes (`-13.2` to `-1400 mW/Km` across insulating and doped cuprates), planar thermal Hall response, and `p* = 0.23` pseudogap onset remains **open**.

## Five Certified Results

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`, `29/29` checks) — Planar Thermal Hall Selection Rules (`arXiv:2310.07696v2`, PRX 14, 011011, 2024):**
   Exact SymPy axial-vector projection across all 32 crystallographic grey point groups in the principal-axis `|| c` setting (`d = 1, 3`; plus `d = 5` for `D4h`/`D2h`), 15 in-plane-oriented subgroups (explicitly showing monoclinic `C2`, `Cs`, `C2h` DO allow linear planar response when their axis/mirror normal lies in-plane), and 27 oriented cuprate/monoclinic magnetic point groups (`2/m'`, `2'/m`, `2'/m'`, `2'`, `m'` tabulated for `|| c`, `|| a`, `|| b`, `|| [110]`); all-orders `B`-odd no-go rules; exact `D4h` domain-orbit cancellation; and 80-dps Arb `sin(1 deg) = 0.0174524064` misalignment exclusion (`14.7x–77.8x` against approximate plot readings from Figs. 3(c) and 4(c)).
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`, `19/19` checks) — Rotational-Phonon Audit & Lieb-Lattice Model (`arXiv:2602.21438v2`, Nov 2026):**
   Exact 80-dps Arb audit of Eq. (S16) (`h / (2 mu_B) = 35.72387 T/THz` vs printed `35.7239`), demonstrating the electronic-to-ionic frequency mismatch `2 M_Cu / (|Z*| m_e) = 1.158e5` (`Z* = 2`) to `2.317e5` (`Z* = 1`); optical rotational-mode thermal freeze-out (`c_2(42 meV, 20 K) / c_2(0) = 5.112e-9`); main-text vs SM `90 K` discrepancy (`0.049` vs `0.0417 mW K^-2 m^-1`, `+17.6%`, and `66 K` vs `70–75 K` zero crossing); and minimal 2D `CuO2` Lieb-lattice Qin–Zhou–Shi non-Hermitian Berry curvature (`N = 48` Python-vs-C++17 `6.13e-10`; `N = 96 -> 144` converged to `5.26e-7`), exposing non-perturbative acoustic-gap saturation at `r = 0.42 THz` (`4.4%` of linear-response slope at `20 K`; actual nonlinear response ratio `kappa_xy(r_paper)/kappa_xy(r_ion_Z2)` is `5,065x` at `20 K` and `10,398x` at `45 K`, NOT `1.159e5x`). The earlier linear-rescaled `1.14e-5 mW/Km` DFT figure is explicitly withdrawn in favor of direct weak-field Lieb-lattice results at `r_ion` (`Z* = 2`: `-7.98e-4` [`N=36`] / `-8.67e-4 mW/Km` [`N=48`] at `20 K`, `> 4.4e4x` below LCO).
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`, `16/16` checks) — Linear-in-`T` Inverse Thermal Hall Resistivity & Universal `W_perp/B` Test (`arXiv:2207.02240v3` [Card source #3], `arXiv:2604.03644v2`, `arXiv:2607.21157v1`):**
   Audits Eqs. (A4)–(A28) of `arXiv:2207.02240v3`, uncovering a `10^12` exponent error on p. 4 (`1.7e-6` / `2.7e-6 s^-1` vs Appendix A `-0.64e6` / `-2.7e6 s^-1`) and a sign/inversion mismatch between p. 4 and p. 9 (confirming Appendix A's printed `kappa_0 = (k_B / 6 pi^2 v)(k_B Theta_D / hbar)^3 (L / v)` already contains `v^2` and matches `68,457` and `15,458 W/(K m)`; earlier missing-`v^2` claim withdrawn); proves exact `p`-cancellation (`rho_H^-1 ~ T^(3-q)` static, `T^(2-q)` soft mode) and exact `Gamma(s+1) zeta(s)` ratios; shows LCO's exact `1–2 K` slope is `2.990` while `30–80 K` crosses over to `0.806` (SCOC `0.955`); and — crediting `arXiv:2604.03644v2` for already noting that cuprates exceed `e/(u k_B)` by `> 10x` — adds reproduced Table I references (`<= 2.4%`) plus compound-by-compound `Gamma_tilde` values and `[3.0, 5.2] km/s` sound-speed brackets for all 7 nonzero cuprate rows of `arXiv:2007.05088v1` Table I (`15.9–440.0` nominal; `>= 11.7` even at `3.0 km/s`).
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`, `15/15` checks) — Mangeolle–Knolle Bosonic Side-Jump (`arXiv:2505.09741v2`, Dec 2025):**
   Independently verifies Eqs. (32), (62), and (G4) against smooth-gauge finite differences and exact `W = K` and `W = I_4` limits (`3.54e-16`), gauge invariance (`4.44e-16`), exact `eta_tilde`-oddness in TR-symmetric Case (c) (`9.71e-17`) vs `eta_tilde`-independence in Case (b) (`0.0`), unbiased random-domain correlator cancellation, background-scattering dilution `1/(1 + r_bg)`, and isotropic radial quadrature (`N = 96` vs C++17 GL-128: `8.79e-6`).
5. **Theorem 5 (`scripts/prove_theorem_5.py`, `data/results_t5.json`, `14/14` checks) — Table I Scaling, `p* = 0.23` Jump, & Metallic NCCO Screening (`arXiv:2007.05088v1`, `arXiv:2003.00111v2`, `arXiv:2310.15892v2`):**
   Crediting `arXiv:2007.05088v1` for already observing similar `|kappa_xy/kappa_xx|` in the three Mott insulators, quantifies dispersion (`max/min`, CV, OLS `alpha, R^2`) across `|kappa_xy/(kappa_xx H)|`, `|rho_H/H|`, and `|kappa_xy/H|` on a field-normalized basis for both `Mott3` (`1.43x`, CV `0.148`, `alpha = 1.097`, `R^2 = 0.980` vs `|rho_H/H|` CV `0.521`, `|kappa_xy/H|` CV `0.893`) and all 7 nonzero cuprate rows (`20.1x` in `kappa_xx`; CV `0.340 < 0.896 < 1.249`, `alpha = 0.874`), explicitly noting that treating `|kappa_xy/(kappa_xx H)|` as the side-jump `tau^0` invariant requires a chiral-scatterer density `n_ch` independent of `tau` and constant across compounds (if the same disorder sets both `tau^{-1} ~ n_ch` and `kappa_xy^sj ~ n_ch tau`, side-jump `kappa_xy^sj` is `tau^0` and falls into the largest-spread `|kappa_xy/H|` class); computes mechanism-dependent `p* = 0.23` vertex-jump lower bounds (`>= 100x` `m=0` or same-disorder side-jump, `>= 41.4x` independent-`n_ch` side-jump, `>= 17.1x` skew at `10 K` using `kappa_zz(0.24)/kappa_zz(0.21) = 1.2/2.9`); and computes exact 3D Yukawa and layered-2D Fetter (1974) Thomas–Fermi screening at `T = 22 K` in metallic NCCO (`x = 0.165`), showing `758x` (3D) / `1499x` (`q_z d = 0`) suppression at `eps_r = 10, m* = 2 m_e`, while exposing the weaker out-of-phase (`q_z d = pi`: `10.5x`, or `2.1x` at `eps_r = 25, m* = 1`) and short-range (`q_BZ = pi/a`) loopholes.

## Figures

![Theorem 2: Optical freeze-out and Lieb-lattice convergence](figures/fig1_t2_freezeout_and_lieb.png)
![Theorem 3: arXiv:2207.02240v3 exact vs Eq. (8) and arXiv:2604.03644v2 scaling test](figures/fig2_t3_lyu_and_behnia.png)
![Theorem 4 and 5: Mangeolle-Knolle Case (c) oddness and Table I scaling](figures/fig3_t4_mk_and_t5_scaling.png)
![Theorem 1 and 5: Planar misalignment bound and metallic NCCO screening](figures/fig4_t1_planar_and_t5_screening.png)

## Reproducibility

Requires Python 3.13 (`sympy`, `python-flint`, `mpmath`, `numpy`, `matplotlib`) and `g++` with C++17 support.

```bash
export PYTHONDONTWRITEBYTECODE=1
python3 -B scripts/run_all.py
python3 -B scripts/make_figures.py
```

Optimization flags (`-O`, `-OO`, `PYTHONOPTIMIZE=1`) are explicitly refused with exit code `2` so every assertion executes. `scripts/tamper_tests.py` runs `42` negative/tamper tests (`42/42` rejected). No copyrighted PDFs or `.tex` sources are redistributed in this repository.

## Repository Layout

- `scripts/common_guard.py` — exit-2 optimization guard, SI 2019 / CODATA 2022 80-dps Arb constants, dynamic check aggregation.
- `scripts/prove_theorem_{1..5}.py` — exact SymPy, Arb, `mpmath`, and NumPy proofs writing `data/results_t{1..5}.json`.
- `cpp/crosscheck_pc471.cpp` — independent ISO C++17 cross-check (`-std=c++17 -O2 -Wall -Wextra -Werror`) writing `data/cpp_crosscheck.json`.
- `scripts/audit_sources.py` — dynamic Python-vs-C++17 and primary-source verification writing `data/audit_summary.json`.
- `scripts/tamper_tests.py` — `42` negative/tamper tests writing `data/tamper_results.json`.
- `scripts/make_figures.py` — generates `figures/fig{1..4}_*.png` directly from `data/*.json`.
- `scripts/run_all.py` — full reproducible pipeline and SHA-256 `data/manifest.json` emitter.
- `docs/SOLUTION.md` — full mathematical derivations, tables, and honest open-scope scoping.
- `docs/LITERATURE_AUDIT.md` — prior-submission boundary (`#9930`, `#11870`) and opened primary sources (2020–2026).

## License

Text, documentation, figures, and derived data: **CC BY 4.0** (`LICENSE`). Source code: **Apache-2.0** (`LICENSE-CODE`).
