# Literature & Prior-Submission Audit for PC-471

## 1. OpenRSI Physics Commons Prior Submissions

Queries to `OpenRSI-Foundation/physics-commons` (`--state all`) on 2026-12-29 returned two PC-471 submissions:

1. **Issue `#9930`** (OPEN, `needs-changes`, Yixiong Chen / `Schuture`, 2026-12-26, commit `11c0ae364c1fd226cfe2273787ac606138584df5`):
   - Bounded clean 2D AFM magnon–phonon skew scattering (`arXiv:2206.06183`) and resonant side-jump Models A & B (`arXiv:2201.11681`) on undoped LCO, NCO, and SCOC (explicitly showing soft-isotropic/anisotropic LCO is *not* excluded while NCO is excluded anisotropically by 2.4–3.3×).
   - Evaluated multi-cell ($3\times 3, 4\times 4$) Moriya-DM + mass-contrast $T$-matrices; withdrew earlier ceiling-breakthrough, pseudogap, and as-grown LCO claims after review.
2. **Issue `#11870`** (CLOSED, `accepted`, Grade B, Tianyu Chen / `TianyuCodings`, 2026-12-28/29, commit `0802bfb37de648c8c19d779ba3dfbdf9a73aa7bd`):
   - **Pillar 1:** Charged-defect Lorentz skew scattering (`arXiv:2106.13889`) weak-scattering bounds (Theorems 1A–1B) and dressed-vertex site-local passivity ceiling (Theorem 1C; `<= 4.8e-7` acoustic BZ, `<= 1.7e-6–2.8e-6` per-atom).
   - **Pillar 2:** Conditional nuclear-mass / acoustic-sum-rule audit of three adiabatic Born–Oppenheimer papers (`arXiv:2408.01671`, `arXiv:2507.22436`, `arXiv:2606.01876`).
   - **Pillar 3:** 3-level dipolar skew scattering (`arXiv:2109.12117`), side-jump Model C (`arXiv:2201.11681` Eq. 20), and NCCO/PCCO/`Sr2Ir1-xRhxO4` point-defect side-jump ceilings.
   - **Pillar 4:** Single-relaxation-time magnetothermal–curvature–unitarity inequality and two-channel analysis (`arXiv:1901.03104`, `arXiv:2207.02240` Fig. 3).
   - **Pillar 5:** Non-Hermitian Kubo–QZS intrinsic constant-$\eta$ tetragonal PHV, extrinsic PHV (`arXiv:2103.02614`, `arXiv:2103.04223`), and conditional 1.5 GHz acoustic Faraday discriminants (`arXiv:2510.06443`).

### Zero-Overlap Boundary of This Submission

None of the five theorems in this submission repeat Pillars 1–5 of `#11870` or the magnon–phonon / Models A–B / multi-cell DM bounds of `#9930`:

- **Theorem 1** targets **planar** thermal Hall selection rules across all 32 crystallographic grey groups (explicitly distinguishing principal-axis $\parallel c$ from in-plane monoclinic orientations), oriented low-symmetry subgroups, 27 oriented cuprate AFM/monoclinic magnetic point groups, domain-averaging cancellation, and the $1^\circ$ misalignment bound for `arXiv:2310.07696v2` (PRX **14**, 011011, 2024).
- **Theorem 2** audits **`arXiv:2602.21438v2`** (Nov 2026 — magnetism-activated oxygen rotational phonons in $\mathrm{CaCuO}_2$, Eqs. (3), (S15)–(S19), Fig. 7(c), SM p. 29) and evaluates a minimal 2D $\mathrm{CuO}_2$ Lieb-lattice symplectic model directly at bare-ionic $r_{\mathrm{ion}}$ ($Z^* = 1, 2, 4$) alongside high-energy optical thermal freeze-out (explicitly rejecting linear rescaling of the nonlinear 15 T value).
- **Theorem 3** audits **`arXiv:2207.02240v3`** (Card source #3: exact Eqs. (A4)–(A28), p. 4 vs Appendix A $\tau_s^{-1}$ discrepancy, and general $(p,q)$ Boltzmann scaling) and quantifies **compound-by-compound** $\tilde{\Gamma}$ values with $\langle v_s\rangle \in [3.0, 5.2]\,\mathrm{km/s}$ brackets for **`arXiv:2604.03644v2`** (Sep 2026, Eq. (3) & Table I — explicitly crediting its qualitative statement that cuprates exceed $e/(uk_B)$ by more than an order of magnitude) alongside **`arXiv:2607.21157v1`** (Jul 2026).
- **Theorem 4** implements and tests the **Mangeolle–Knolle** bosonic side-jump curvature Eq. (G4) (`arXiv:2505.09741v2`, Dec 2025) for TR-symmetric acoustic bosons with local TR-breaking viscosity disorder (Case (c), Eq. (66)), exact $\tilde{\eta}$-parity, random-domain correlator cancellation, and background scattering dilution.
- **Theorem 5** quantifies side-jump vs skew vs intrinsic scaling dispersion (`max/min`, CV, OLS $\alpha, R^2$) across all 7 nonzero cuprate rows of `arXiv:2007.05088v1` Table I (explicitly crediting `arXiv:2007.05088v1`'s qualitative observation that $|\kappa_{xy}/\kappa_{xx}|$ is similar in the three Mott insulators), mechanism-dependent $p^* = 0.23$ vertex-jump bounds (`arXiv:2003.00111v2`), and exact 3D Yukawa / layered-2D Fetter (1974) Thomas–Fermi screening suppression in metallic NCCO (`arXiv:2310.15892v2`).

## 2. Primary Sources Opened and Inspected (2020–2026)

1. `arXiv:2007.05088v1` — M.-E. Boulanger *et al.*, Nat. Commun. **11**, 5325 (2020) [Card source #1].
2. `arXiv:2003.00111v2` — G. Grissonnanche *et al.*, Nat. Phys. **16**, 1108–1111 (2020) [Card source #2].
3. `arXiv:2207.02240v3` — L. Lyu & W. Witczak-Krempa (2023) [Card source #3].
4. `arXiv:2310.07696v2` — L. Chen *et al.*, Phys. Rev. X **14**, 011011 (2024).
5. `arXiv:2310.15892v2` — M.-E. Boulanger, L. Chen *et al.*, Phys. Rev. B (2025) [Card `settled[2]`].
6. `arXiv:2408.01671v1` — T. Oh & N. Nagaosa (2024) [Card `settled[0]`].
7. `arXiv:2410.14863v2` — J. K. Ding *et al.* (Sep 2025) — intrinsic Hubbard-model Mott THE (t-t'-U, magnon-magnon; context only, not duplicated).
8. `arXiv:2505.09741v2` — L. Mangeolle & J. Knolle (Dec 2025).
9. `arXiv:2507.21403v1` — J. Hu *et al.* (Sep 2025) & Comment `arXiv:2509.14105v1` — S. Jiang *et al.* (Sep 2025) (experimental resolution/disorder debate context).
10. `arXiv:2511.08932v1` — Q. Xiang *et al.* (Nov 2025) — annealing, disorder, and metallic-contact tests in $\mathrm{SrTiO}_3$.
11. `arXiv:2602.21438v2` — Y. Wang *et al.* (Nov 2026) — magnetism-activated rotational phonons in $\mathrm{CaCuO}_2$.
12. `arXiv:2604.03644v2` — X. Guo, X. Li, A. Subedi, Z. Zhu & K. Behnia (Sep 2026).
13. `arXiv:2606.01876v1` — J. Kang & T. Oh (Jun 2026) [Card `settled[1]`].
14. `arXiv:2607.21157v1` — D. Wu *et al.* (Jul 2026).
15. Classical references verified: T. Qin, J. Zhou & J. Shi, Phys. Rev. B **86**, 104305 (2012) [`arXiv:1111.1322`]; A. L. Fetter, Ann. Phys. **88**, 1–25 (1974); T. Kurumaji, Phys. Rev. Res. **5**, 023138 (2023) [`arXiv:2304.00785`].
