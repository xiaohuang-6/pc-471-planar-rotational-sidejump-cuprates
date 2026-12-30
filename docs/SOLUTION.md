# Certified Partial Results Toward PC-471: Symmetry Selection Rules, Rotational Phonons, Boltzmann Thermal Hall Resistivity, Bosonic Side-Jump, and Cross-Compound Screening in Cuprate Mott Insulators

## 1. Scope and Boundary Against Prior Submissions

This document presents **five certified, assumption-explicit partial results** toward OpenRSI Physics Commons problem **PC-471** (`PC-000471`): *"Microscopic origin of the phonon thermal Hall response of cuprate Mott insulators."* It does **not** claim to solve PC-471 completely; identifying the microscopic coupling generating the universal negative sign, magnitudes across undoped and doped cuprates, planar response, and `p* = 0.23` pseudogap jump remains **open**.

Prior Physics Commons submissions checked on 2026-12-29:
- **Issue `#9930`** (OPEN, `needs-changes`): clean 2D AFM magnon–phonon skew scattering (`arXiv:2206.06183`), side-jump Models A/B (`arXiv:2201.11681`) on undoped LCO/NCO/SCOC, and multi-cell DM + mass-contrast $T$-matrices.
- **Issue `#11870`** (CLOSED, `accepted`, Grade B): charged-defect Lorentz bounds (`arXiv:2106.13889`), adiabatic BO nuclear-mass audits (`arXiv:2408.01671`, `arXiv:2507.22436`, `arXiv:2606.01876`), 3-level dipolar skew scattering (`arXiv:2109.12117`), side-jump Model C and NCCO/iridate ceilings, single-$\tau$ magnetothermal–curvature–unitarity inequality, and constant-$\eta$ tetragonal QZS/Faraday bounds.

All five theorems below have **zero overlap** with `#9930` and `#11870`.

---

## 2. Theorem 1 — Exact Onsager–Casimir Selection Rules & Misalignment Bounds for the Planar Phonon Thermal Hall Effect (`arXiv:2310.07696v2`)

### 2.1 Formulation and Exact Axial Transformation Law

By Onsager–Casimir reciprocity $\kappa_{ij}(-\mathbf{B}) = \kappa_{ji}(\mathbf{B})$, the $\mathbf{B}$-odd antisymmetric thermal conductivity tensor is uniquely parameterized by the axial Hall vector $h_k(\mathbf{B}) = \frac{1}{2}\epsilon_{kij}\kappa_{ij}^{\mathrm{odd}}(\mathbf{B})$ with $h_k(-\mathbf{B}) = -h_k(\mathbf{B})$. Because both $\mathbf{h}$ and $\mathbf{B}$ are **axial** vectors (invariant under spatial inversion $I = -\mathbb{I}_3$, since $\det(I)\,I = +\mathbb{I}_3$), a magnetic point-group element $(R, t)$ ($t = +1$ unitary, $t = -1$ antiunitary $\mathcal{T} R$) imposes:
$$\mathbf{h}(\mathbf{B}) = t \det(R)\, R\, \mathbf{h}\!\left(t \det(R)\, R^\top \mathbf{B}\right).$$
For every **odd** homogeneous degree $d$ of $\mathbf{h}(\mathbf{B})$, the two factors of $t$ cancel identically ($\mathbf{h}(-\mathbf{v}) = -\mathbf{h}(\mathbf{v})$), so all odd-order $\mathbf{B}$-responses depend only on the parent unitary axial representation. For $d = 0$ (spontaneous zero-field anomalous thermal Hall effect), $t$ survives and distinguishes magnetic groups (e.g., canted-AFM `m'm'm` allows $h_z(0) \neq 0$) from grey groups (`4/mmm1'`, `mmm1'`).

### 2.2 Exact Classification & All-Orders No-Go Rules

Exact rational-arithmetic SymPy nullspace projection (`scripts/prove_theorem_1.py`, `29/29` checks):
- **32 crystallographic grey groups in the principal-axis $\parallel c$ (unique-axis $z$) setting:** When the principal axis (and unique twofold axis / mirror normal for monoclinic groups) lies along $c$, at linear order ($d = 1$) **only** `C1` and `Ci` allow either planar-parallel $h_z(B_x,0,0)$ or planar-perpendicular $h_z(0,B_y,0)$. At cubic order ($d = 3$), planar-parallel $h_z(B_x,0,0)$ opens in `C1`, `Ci`, `C3`, `S6`, `C3v`; planar-perpendicular $h_z(0,B_y,0)$ opens in `C1`, `Ci`, `C3`, `S6`, `D3`, `D3d`. *(Crucial orientation caveat: this restriction holds specifically for the principal-axis $\parallel c$ setting; monoclinic groups `C2`, `Cs`, `C2h` DO allow linear planar Hall response whenever their twofold axis or mirror normal lies in the $ab$ plane — see below. Higher-symmetry groups `C3..C6h` also carry off-diagonal antisymmetric in-plane entries if their unique axis were tilted off $c$, which does not occur in layered $c$-normal cuprates.)*
- **High-symmetry cuprate groups:** `D4h` (`I4/mmm`: NCCO, Eu-LSCO, Nd-LSCO, SCOC) has invariant dimensions `(d=1: 2, d=3: 5, d=5: 10)` and `D2h` (`Bmab`/`Pmmm`: LCO, YBCO) has `(d=1: 3, d=3: 9, d=5: 18)` — both yield **identically zero** $h_z(B_x,0,0)$ and $h_z(0,B_y,0)$ at $d = 1, 3, 5$. In fact, any group containing $C_{2x}$ or $\sigma_x$ maps $(B_x,0,0) \mapsto (+B_x,0,0)$ and $h_z \mapsto -h_z$, forbidding planar-parallel $h_z(B_x,0,0)$ to **all odd orders in $B_x$**; analogously, $C_{2y}$ or $\sigma_y$ forbids planar-perpendicular $h_z(0,B_y,0)$ to all odd orders in $B_y$.
- **In-plane oriented low-symmetry subgroups (including monoclinic `C2`, `Cs`, `C2h` with axis/mirror normal in the $ab$ plane):**
  - `C2_x`, `Cs_x`, `C2h_x` ($2 \parallel a$ or $\sigma \perp a$): forbid `H // a` ($h_z(B_x)=0$), allow linear `H // b` ($h_z(B_y)=\chi_{zy} B_y$).
  - `C2_y`, `Cs_y`, `C2h_y` ($2 \parallel b$ or $\sigma \perp b$, i.e., standard unique-axis-$b$ monoclinic setting): allow linear `H // a` ($h_z(B_x)=\chi_{zx} B_x$), forbid `H // b` ($h_z(B_y)=0$).
  - `C2_110`, `Cs_110`, `C2h_110` ($2 \parallel [110]$ or $\sigma \perp [110]$): allow both, locked to exact **equal magnitude and opposite sign** ($\chi_{zx} = -\chi_{zy}$).
  - `C2h_z` ($2 \parallel c, \sigma \perp c$), `C2v_x`, `C2v_y`, `C2v_z`: forbid both.
- **27 oriented cuprate magnetic point groups (explicit axis orientations):**
  - Orthorhombic/tetragonal groups `4/mmm1'`, `mmm1'`, `m'mm`, `mm'm`, `mmm'`, `4'/m'm'm`, `4/m'm'm'`, `4'/mmm'`, and `4/mm'm'` all forbid both planar-parallel and planar-perpendicular $\mathbf{B}$-odd components at $d = 1$ (and $d = 3$); `m'm'm` (canted LCO) and `4/mm'm'` allow spontaneous $h_z(0) \neq 0$.
  - **Monoclinic magnetic groups depend explicitly on the orientation of the twofold axis / mirror normal** (because antiunitary factors cancel for all odd $d$, leaving the same odd-$\mathbf{B}$ rules as unitary `C2h`/`C2`/`Cs`):
    - Unique axis $\parallel c$ (`2/m'`, `2'/m`, `2'/m'_z`, `m'_z`, `2'_z`): **forbid** both planar $\mathbf{B}$-odd components at $d = 1, 3$ (and $h_z(0)=0$).
    - Unique axis $\parallel a$ (`2/m'_x`, `2'/m_x`, `2'/m'`, `m'_x`, `2'`): **allow** linear `H // b` ($\chi_{zy} \neq 0$) and forbid `H // a`; `2'/m'`, `m'_x`, `2'` also allow spontaneous $h_z(0) \neq 0$.
    - Unique axis $\parallel b$ (`2/m'_y`, `2'/m_y`, `2'/m'_y`, `m'`, `2'_y`): **allow** linear `H // a` ($\chi_{zx} \neq 0$) and forbid `H // b`; `2'/m'_y`, `m'`, `2'_y` also allow spontaneous $h_z(0) \neq 0$.
    - Unique axis $\parallel [110]$ (`2/m'_110`, `2'/m_110`): **allow** both linear planar components locked to $\chi_{zx} = -\chi_{zy}$.

### 2.3 Domain-Averaging Cancellation & `1 deg` Misalignment Exclusion

1. **Exact $D_{4h}$-orbit average:** Averaging an arbitrary $3\times 3$ linear susceptibility $\chi^{(1)}$ over all 16 elements of $D_{4h}$ annihilates every off-diagonal component identically (`C++17` cross-check max off-diagonal `< 1e-15`), leaving $\mathrm{diag}(\alpha_\perp, \alpha_\perp, \alpha_\parallel)$. Hence unbiased random local defects or equal-population structural twins **cannot** generate a macroscopic linear-in-$B$ planar $\kappa_{xy}$; either a global population imbalance $\Delta f \neq 0$ (breaking $C_{2x}$/$\sigma_x$) or field-trained magnetic/chiral domain switching (giving a hysteretic/odd-in-$\mathrm{sgn}(B_x)$ component) is required.
2. **Experimental misalignment bound (`arXiv:2310.07696v2` Methods: $|\delta\theta| \le 1^\circ$):** With 80-dps Arb $\sin(1^\circ) = 0.01745240643728351\ldots$ (and $\sin^2 1^\circ = 3.046\times 10^{-4}$, $\sin^3 1^\circ = 5.316\times 10^{-6}$), approximate peak readings from visually inspected PNGs of Figs. 3(c) and 4(c) give:
   - `NCCO x = 0.04` (15 T, Fig. 3(c)): $|\kappa_{xy}(H\parallel a)| \approx 1.9$, $|\kappa_{xy}(H\parallel b)| \approx 0.45$, $|\kappa_{xy}(H\parallel c)| \approx 1.4\,\mathrm{W/(K\,m)}$ — ratios `1.36` (`77.8x` above $\sin 1^\circ$; conservative `-20%`: `62.2x`; **exceeds $1.0$, impossible from any linear tilt**) and `0.321` (`18.4x`; conservative: `14.7x`; requires $18.7^\circ$ tilt). Moreover, $|H\parallel a|/|H\parallel b| \approx 4.2$ with **same** negative sign contradicts a single `C2h_110` domain ($\chi_{zx} = -\chi_{zy}$).
   - `Eu-LSCO p = 0.21` (15 T, ~6 K, Fig. 4(c)): $|\kappa_{xy}(H\parallel a)/T| \approx 0.60$ vs $|\kappa_{xy}(H\parallel c)/T| \approx 1.25\,\mathrm{mW/(K^2\,m)}$ — ratio `0.48` (`27.5x`; conservative: `22.0x`; requires $28.7^\circ$ tilt).

---

## 3. Theorem 2 — Audit of Magnetism-Activated Rotational Phonons (`arXiv:2602.21438v2`) & Minimal 2D $\mathrm{CuO}_2$ Lieb-Lattice Analysis

### 3.1 Electronic-vs-Ionic Gyrotropic Calibration & Internal Consistency

From exact SI 2019 / CODATA 2022 constants in 80-dps Arb (`scripts/prove_theorem_2.py`, `19/19` checks):
- `arXiv:2602.21438v2` Eq. (S16) gives $B_{\mathrm{eff}} = \frac{h}{g\mu_B} r = 35.7239\,r_{\mathrm{THz}}$ ($g = 2$), reproduced exactly to `35.7238676 T/THz` ($B_{\mathrm{eff}} = 15.004\,\mathrm{T}$ at $r = 0.42\,\mathrm{THz} = 1.7370\,\mathrm{meV}$).
- However, in the ionic equation of motion $(D(\mathbf{q}) - \omega^2\mathbb{I} - 2i\omega G)\mathbf{e} = 0$, the bare ionic Lorentz matrix element is $G_{xy} = Z^*_{\mathrm{Cu}} e B / (2 M_{\mathrm{Cu}})$, i.e., $r_{\mathrm{ion}} = G_{xy}/(2\pi) = Z^*_{\mathrm{Cu}} e B / (4\pi M_{\mathrm{Cu}})$. SymPy proves the exact frequency ratio $r_{\mathrm{elec}}/r_{\mathrm{ion}} = 2 M_{\mathrm{Cu}} / (|Z^*_{\mathrm{Cu}}| m_e)$ at $B = 15\,\mathrm{T}$ ($r_{\mathrm{paper}} = 0.42\,\mathrm{THz}$ corresponds to $15.004\,\mathrm{T}$):
  - $Z^* = 1$: $r_{\mathrm{ion}} = 1.812\times 10^{-6}\,\mathrm{THz}$ ($r_{\mathrm{paper}}/r_{\mathrm{ion}} = \mathbf{2.317\times 10^5\times}$)
  - $Z^* = 2$: $r_{\mathrm{ion}} = 3.625\times 10^{-6}\,\mathrm{THz}$ ($r_{\mathrm{paper}}/r_{\mathrm{ion}} = \mathbf{1.159\times 10^5\times}$; exact $2 M_{\mathrm{Cu}}/(2m_e) = 1.158\times 10^5$)
  - $Z^* = 3$: $r_{\mathrm{ion}} = 5.437\times 10^{-6}\,\mathrm{THz}$ ($r_{\mathrm{paper}}/r_{\mathrm{ion}} = \mathbf{7.725\times 10^4\times}$)
  - $Z^* = 4$: $r_{\mathrm{ion}} = 7.250\times 10^{-6}\,\mathrm{THz}$ ($r_{\mathrm{paper}}/r_{\mathrm{ion}} = \mathbf{5.793\times 10^4\times}$)
- **Correction & withdrawal of earlier linear-rescaled DFT estimate:** An earlier revision reported $|\kappa_{xy}^{\mathrm{bare}}| \approx 1.14\times 10^{-5}\,\mathrm{mW/(K\,m)}$ by dividing `-0.0294 * 45` by `1.158e5`. **We explicitly withdraw that figure** for two reasons: (1) `arXiv:2602.21438v2` SM p. 29 reports a *nonlinear* field dependence at $B_{\mathrm{eff}} = 15\,\mathrm{T}$ (and in our Lieb-lattice model below, the actual response ratio $\kappa_{xy}(r_{\mathrm{paper}})/\kappa_{xy}(r_{\mathrm{ion}}, Z^*=2)$ is `3,313×` at `15 K`, `5,065×` at `20 K`, `10,398×` at `45 K`, `11,000×` at `50 K`, and `18,508×` at `90 K`, *not* `1.159e5×`), so linear rescaling of the 15 T DFT value is invalid; and (2) `-0.0294` is the SM `50 K` ratio (`-1.47/50`), not a `45 K` value. A rigorous bare-ionic bound on the authors' DFT force-constant model requires re-evaluating it directly at $B_{\mathrm{eff}} = r_{\mathrm{ion}}(h/2\mu_B) \approx 1.295\times 10^{-4}\,\mathrm{T}$ ($Z^* = 2$), where the response is linear; in §3.2 we instead report **direct weak-field calculations** on our minimal 2D $\mathrm{CuO}_2$ Lieb-lattice model.
- **Internal discrepancy noted (visual PNG + SM check):** `arXiv:2602.21438v2` main text p. 11 states $\kappa_{xy}/T$ crosses zero near `66 K`, has a minimum near `-0.027 mW K^-2 m^-1` near `45 K`, and reaches `0.049 mW K^-2 m^-1` at `90 K`, whereas SM p. 29 reports a minimum of `-1.47 mW/(K m)` (`-0.0294 mW K^-2 m^-1`) near `50 K`, zero crossing in `[70, 75] K`, and $\kappa_{xy}(90\,\mathrm{K}) = 3.75\,\mathrm{mW/(K\,m)} \Rightarrow 0.04167\,\mathrm{mW K^{-2} m^{-1}}$ (`+17.6%` discrepancy; cropped Fig. 7(c) PNG confirms the `90 K` dot lies near `0.042` and the `70 K` dot slightly below zero).

### 3.2 Optical Thermal Freeze-Out & Minimal 2D $\mathrm{CuO}_2$ Lieb-Lattice Model

In 80-dps `mpmath`, the Qin–Zhou–Shi weight $c_2(\rho)$ normalized to $c_2(0) = \pi^2/3$ yields at $T = 20\,\mathrm{K}$: `0.2824` (`5 meV`), `0.0435` (`10 meV`), `1.655e-4` (`22 meV`), **`5.112e-9` (`42 meV`)**, **`6.893e-11` (`50 meV`)**, and **`1.904e-14` (`65 meV`)**. Thus at $T = 15\text{–}25\,\mathrm{K}$ the high-energy 42–66 meV oxygen rotational modes are exponentially frozen out by `10⁸–10¹⁴×` in any harmonic intrinsic Berry-curvature sum; low-$T$ intrinsic transport is overwhelmingly acoustic.

In a minimal 2D $\mathrm{CuO}_2$ Lieb-lattice harmonic model (`Cu, O_x, O_y`; acoustic sum rule error `1.53e-16`; non-Hermitian Kubo vs finite-difference projector error `2.40e-9`; pointwise $\sum_{n=1}^{12}\Omega_n = -1.67\times 10^{-16}$; TRS $r=0$ curvature `< 1e-12`; staggered $O_x/O_y$ gyrotropic coupling gives exact zero $\kappa_{xy}$):
- At $r = 0.42\,\mathrm{THz} = 1.737\,\mathrm{meV}$: `N = 48` Python agrees with independent ISO C++17 to `6.13e-10`; C++17 `N = 96 -> 144` converges to **`5.26e-7`** (`-4.0154 mW/Km` at `20 K`, `-9.6656` at `45 K`, `-14.7056` at `90 K`).
- **Non-perturbative acoustic-gap finding & direct weak-field bare-ionic calculations:** Because $r = 1.737\,\mathrm{meV}$ opens a $\sim 2\,\mathrm{meV}$ gap between the lowest acoustic modes near $\Gamma$, it lies deep in the nonlinear regime — $\kappa_{xy}(r_{\mathrm{paper}})$ is only **`4.40%`** (`20 K`), **`9.03%`** (`45 K`), and **`9.55%`** (`50 K`) of $100\,\kappa_{xy}(0.01\,r_{\mathrm{paper}})$. Directly evaluating the Lieb model in the linear bare-ionic regime (`N = 36`, exact linearity verified by $\kappa_{xy}(Z^*=4)/\kappa_{xy}(Z^*=1) = 3.99999993$ at `20 K` and `0.01 r_paper` vs `r_ion(Z*=2)` matching linear scaling to `<= 0.64%` at `20, 45, 50 K`) yields:
  - $Z^* = 1$ (`N = 36`): `-3.99e-4 mW/Km` (`20 K`), `-4.66e-4` (`50 K`)
  - $Z^* = 2$ (`N = 24 / 36 / 48`): `-6.90e-4 / -7.98e-4 / -8.67e-4 mW/Km` (`20 K`); `-8.44e-4 / -9.31e-4 / -9.92e-4` (`50 K`) — note the slow `6–8%` drift from `N = 36 -> 48` reflecting the weak-field acoustic Berry-curvature tail near $\Gamma$, still **`4.45×10⁴×`** (`N = 48`) to **`4.84×10⁴×`** (`N = 36`) below LCO `-38.6 mW/Km` and **`2.66×10⁵×`** (`N = 36`) below NCO `-212.5 mW/Km` at `20 K` (`4.15×10⁴×` below LCO at `50 K`, `N = 36`).
  - $Z^* = 4$ (`N = 36`): `-1.60e-3 mW/Km` (`20 K`), `-1.86e-3` (`50 K`).
  - Actual nonlinear response ratios $\kappa_{xy}(r_{\mathrm{paper}})/\kappa_{xy}(r_{\mathrm{ion}}, Z^*=2)$ on `N = 36` are **`3,313×` (`15 K`), `5,065×` (`20 K`), `10,398×` (`45 K`), `11,000×` (`50 K`), and `18,508×` (`90 K`)** — demonstrating directly why dividing the nonlinear 15 T DFT value by `1.158e5` is invalid. *(Model caveat: this 2D Lieb lattice uses representative harmonic springs rather than the full 3D DFT force constants of `arXiv:2602.21438v2`, so it establishes the weak-field magnitude scale and nonlinearity mechanism rather than a rigorous bound on the paper's DFT calculation.)*
- **Unexcluded:** A strongly exchange-enhanced *effective* gyrotropic coupling $r_{\mathrm{eff}} \gg r_{\mathrm{ion}}$ ($B_{\mathrm{eff}} \gg 15\,\mathrm{T}$, as SM p. 29 notes) or extrinsic skew scattering of acoustic phonons off fluctuating spin textures coupled to rotational modes.

---

## 4. Theorem 3 — Boltzmann Scaling of $\rho_H^{-1}(T)$ (`arXiv:2207.02240v3`) & Universal `W_perp/B` Test (`arXiv:2604.03644v2`, `arXiv:2607.21157v1`)

### 4.1 Audit of `arXiv:2207.02240v3` (Card Source #3)

Using 80-dps Arb and 50-dps adaptive `mpmath.quad` cross-checked against 128-point composite Gauss–Legendre in ISO C++17 (relative error `1.48e-16` on LCO `20 K` $\kappa_{xx}$ and `1.48e-15` on `50 K` $\rho_H^{-1}$):
1. **12-order-of-magnitude exponent error on p. 4:** Main text quotes $\tau_s^{-1} = 1.7\times 10^{-6}\,\mathrm{s}^{-1}$ (LCO) and $2.7\times 10^{-6}\,\mathrm{s}^{-1}$ (SCOC), whereas Appendix A Eqs. (A10)–(A11) give $-0.64\times 10^6\,\mathrm{s}^{-1}$ and $-2.7\times 10^6\,\mathrm{s}^{-1}$ (verified from $\tau_s^{-1} = (v/L)\bar{\tau}_s^{-1} = -6.374\times 10^5$ and $-2.674\times 10^6\,\mathrm{s}^{-1}$: errors of **`3.75×10¹¹×`** and **`9.90×10¹¹×`**).
2. **Exact $\kappa_0$ verification (earlier missing-`$v^2$` claim withdrawn):** An earlier revision mistakenly claimed Appendix A omitted the square on $v$ in $\kappa_0$; **we withdraw that claim**. Direct inspection of Appendix A p. 7 confirms the paper prints $\kappa_0 \equiv \frac{k_B}{6\pi^2 v}\left(\frac{k_B\Theta_D}{\hbar}\right)^3 \frac{L}{v}$, which **already contains $v^2$** (and p. 4 likewise prints $\kappa_L = \frac{k_B\omega_D^3}{6\pi^2 v}\frac{L}{v}a^3$), reproducing `68,457 W/(K m)` (LCO, `0.67%` from printed `6.8e4`) and `15,458 W/(K m)` (SCOC, `1.70%` from printed `1.52e4`).
3. **Sign & inversion inconsistency in Eq. (8) / Eq. (A24):** Page 4 defines $\tilde{\tau}_s^{-1} = \frac{e}{4}\frac{\tau_s^{-1}}{v/L}$ and omits the minus sign on $\kappa_{xx}^2/\kappa_{xy} = \kappa_L \tilde{\tau}_s t$; p. 9 writes $\tilde{\tau}_s = \frac{e}{4}\bar{\tau}_s^{-1} = -\frac{e}{4}\frac{\tau_s^{-1}}{v/L}$. SymPy verifies the exact integration-by-parts asymptotic expansion of Eq. (A22)–(A24) (`ibp_rem_deriv = 0`), confirming prefactor $e/4$. Over `30–80 K`, Eq. (8) approximates Eqs. (A4)–(A5) to `13.8%` (LCO) and `3.6%` (SCOC).

### 4.2 Exact General $(p, q)$ Boltzmann Theorem

For $\tau^{-1}(\omega) \propto \omega^p$ ($p < 3$) and $\tau_s^{-1}(\omega) \propto \omega^q$ in 3D Debye acoustics ($T \ll \Theta_D$):
$$\kappa_{xx} \propto T^{3-p}, \qquad \kappa_{xy} \propto T^{3-2p+q} \implies \rho_H^{-1}(T) = -\frac{\kappa_{xx}^2}{\kappa_{xy}} \propto T^{\,3-q}$$
with **exact cancellation of $p$** and exact zeta prefactor ratio $\frac{[\Gamma(5-p)\zeta(4-p)]^2}{\Gamma(5-2p+q)\zeta(4-2p+q)}$ (verified to `< 1e-35` for $s = 2,\dots,6$). For a soft dynamical mode with $\tau_s^{-1} \propto T\omega^q$, $\rho_H^{-1} \propto T^{2-q}$. Thus constant $\tau_s^{-1}$ ($q=0$) gives $T^3$ in the true boundary regime — confirmed numerically on `arXiv:2207.02240v3`'s own parameters at `1–2 K`: **`2.990`** (LCO) and **`2.999`** (SCOC) — bending via Rayleigh/Umklapp cutoff to `2.024` / `2.472` at `5–10 K` and `0.806` / `0.955` at `30–80 K`. Comparing `arXiv:2607.21157v1` ($w_{xy} \propto T^{-1}$ in LCO and LSNO-1/3 vs $T^{-2}$ in $\mathrm{SrTiO}_3$ vs $\ln(1/T)$ in LSCO `p=0.06`) therefore reflects distinct effective $q$ indices (or crossover windows), not a single universal power law.

### 4.3 Cuprate Quantification Beyond `arXiv:2604.03644v2` Eq. (3) and Eq. (4)

`arXiv:2604.03644v2` (p. 6) **already states** that in complex oxides including cuprates, $|W_\perp/B|$ exceeds $e/(uk_B)$ by more than an order of magnitude (with substantial $T$-dependence) and therefore departs from its $\tilde{\Gamma} \simeq 1$ scaling for simple insulators. Table I of `arXiv:2604.03644v2` tabulates only the 6 simple/piezoelectric reference solids (`Si, Ge, Black P zz/ac, WS2, SiO2, LiNbO3`); what our computation **adds** is (i) exact independent reproduction of all 7 reference rows to `0.14%–2.43%`, (ii) compound-by-compound $\tilde{\Gamma} = |W_\perp/B| / (e/uk_B)$ values across **all 7 nonzero cuprate rows** of `arXiv:2007.05088v1` Table I (including `SCOC`, `LCO J // c`, `LSCO 0.06`, `Eu-LSCO 0.08`, and `Nd-LSCO 0.21 J // c`), and (iii) an explicit sound-velocity sensitivity bracket $\langle v_s\rangle \in [3.0, 5.2]\,\mathrm{km/s}$ ($u = \frac{1}{2}\rho_M \langle v_s\rangle^2$) demonstrating that elastic-modulus uncertainty cannot close the gap for any row (even `NCO` stays `>= 11.7×` above unity at the softest `3.0 km/s`):
- `Nd2CuO4`: `15.9` (`[11.7, 35.2]`)
- `Sr2CuO2Cl2`: `50.2` (`[36.9, 110.8]`)
- `La2CuO4`: `81.8` (`[56.8, 170.6]`)
- `La2CuO4 (J // c)`: `30.5` (`[21.2, 63.7]`)
- `LSCO p=0.06`: `298.4` (`[207.2, 622.6]`)
- `Eu-LSCO p=0.08`: `172.3` (`[119.6, 359.5]`)
- `Nd-LSCO p=0.21 (J // c)`: `440.0` (`[305.6, 918.0]`)

SymPy also proves $\frac{1}{2} - \frac{\Theta}{1+\Theta^2} = \frac{(1-\Theta)^2}{2(1+\Theta^2)} \ge 0$ (exact maximum `1/2` at $\Theta = 1$) for the Senftleben–Beenakker Eq. (4).

---

## 5. Theorem 4 — Mangeolle–Knolle Bosonic Side-Jump Curvature (`arXiv:2505.09741v2`, Dec 2025)

Implementing Eq. (G4) of `arXiv:2505.09741v2` Appendix G verbatim on the 4-component continuum acoustic-boson model of Sec. V.C (Eqs. 58–66, with real-symmetric viscosity matrix $B = \begin{pmatrix}0 & -i\sigma_y \\ i\sigma_y & 0\end{pmatrix}$ and positive-definite symmetrization $S_0 = H_{\mathrm{clean}}^{-1/2} U$) yields (`15/15` checks):
1. **Exact consistency of published Eqs. (32), (62), and (G4):** Matches smooth-gauge finite differences of Eq. (32) directly; reduces to exact Berry curvature $\Omega_{xy}$ at both $W = K$ and $W = \mathbb{I}_4$ to **`3.54×10⁻¹⁶`**; gauge-invariant under arbitrary diagonal complex rescaling $S_0 \to S_0 \Lambda$ to **`4.44×10⁻¹⁶`**.
2. **Case (c) ($\eta_{\mathrm{clean}} = 0$, $\Omega_{\mathrm{clean}} \equiv 0$, $W = H + \chi\tilde{\eta} p^2 B$):** Strictly **odd** in $\tilde{\eta}$ (`9.71e-17` at $|\tilde{\eta}| = 0.10$), linear for small $\tilde{\eta}$ (`4.0000×` on `0.005 -> 0.02`), isotropic (`< 1e-11` across 8 angles), and vanishes identically at $\tilde{\eta} = 0$. By contrast, Case (b) ($\eta_{\mathrm{clean}} \neq 0$, $W = \chi\tilde{\eta} p^2 B$) is **strictly independent** of $\tilde{\eta}$ (`0.00e+00`) because $\tilde{\eta}$ cancels between numerator and denominator of Eq. (G4).
3. **Random-domain cancellation & dilution:** SymPy confirms that for unbiased equal-weight $\pm\tilde{\eta}$ disorder populations, $\frac{1}{2}[(H+\tilde{\eta}V)^2 + (H-\tilde{\eta}V)^2]$ has zero linear-in-$\tilde{\eta}$ cross term, while a net bias $\Delta f = f_+ - f_-$ retains $2\Delta f H V$. Adding independent TR-symmetric background scattering $\Gamma_0$ dilutes $\kappa_{xy}^{\mathrm{dis}}/\kappa_{xx}$ by exact factor $1/(1 + r_{\mathrm{bg}})$ ($r_{\mathrm{bg}} = \Gamma_0/\Gamma_{\mathrm{TRB}}$). Radial midpoint quadrature (`N = 96`) agrees with independent ISO C++17 128-point Gauss–Legendre to **`8.79×10⁻⁶`**.

---

## 6. Theorem 5 — Table I Scaling, `p* = 0.23` Jump Bounds, and Metallic NCCO Screening

1. **Quantitative cross-compound dispersion (`arXiv:2007.05088v1` Table I, p. 20 PNG; `14/14` checks):**
   `arXiv:2007.05088v1` (pp. 4–5, Fig. 4) **already notes** that $|\kappa_{xy}/\kappa_{xx}|$ is similar in magnitude ($\simeq 0.3\text{–}0.4\%$ at $15\,\mathrm{T}$) and temperature dependence across the three undoped Mott insulators (`NCO`, `SCOC`, `LCO`). What our computation **adds** is a field-normalized, side-by-side statistical comparison of three candidate ratio classes (`|kappa_xy/H|`, `|kappa_xy/(kappa_xx H)|`, `|rho_H/H|`) — normalizing LCO's `12 T` row to per-Tesla — **and** extending the test to all 7 nonzero cuprate rows of Table I (adding `LCO J // c`, `LSCO 0.06`, `Eu-LSCO 0.08`, and `Nd-LSCO 0.21 J // c`, expanding the $\kappa_{xx}$ span from `7.11×` to `20.1×`):
   - Across the 3 undoped in-plane Mott insulators (`7.11×` in $\kappa_{xx}$, `9.53×` in $|\kappa_{xy}|$): $|\kappa_{xy}/(\kappa_{xx} H)|$ spans **`1.43×`** (CV **`0.148`**) versus **`5.30×`** (CV `0.521`) for $|\rho_H|/H$ (skew $\tau^0$ under independent skew rate) and **`9.53×`** (CV `0.893`) for $|\kappa_{xy}|/H$; log-log OLS yields $\alpha = 1.097$ ($R^2 = 0.9799$).
   - Across all 7 nonzero cuprate rows (`20.1×` in $\kappa_{xx}$): CV ordering persists, with $|\kappa_{xy}/(\kappa_{xx} H)|$ `0.340` (`3.14×`) < $|\rho_H|/H$ `0.896` (`26.6×`) < $|\kappa_{xy}|/H$ `1.249` (`16.1×`), and $\alpha = 0.874$ ($R^2 = 0.8556$).
   - **Critical physical assumption & caveat:** Treating $|\kappa_{xy}/(\kappa_{xx} H)|$ as the side-jump $\tau^0$ invariant assumes a **chiral-scatterer density $n_{\mathrm{ch}}$ independent of the total phonon lifetime $\tau$ and the same across compounds** (i.e., a separate TR-symmetric scattering mechanism dominates $\kappa_{xx}\propto\tau$, while $\kappa_{xy}^{\mathrm{sj}}\propto n_{\mathrm{ch}}\tau$). **If instead the same disorder sets both $\tau^{-1}\propto n_{\mathrm{ch}}$ and side-jump $\kappa_{xy}^{\mathrm{sj}}\propto n_{\mathrm{ch}}\tau$, then side-jump $\kappa_{xy}^{\mathrm{sj}}$ is lifetime-independent ($\tau^0$) and falls into the $|\kappa_{xy}/H|$ class — the class with the *largest* spread** (`9.53×`, CV `0.893` for `Mott3`; `16.1×`, CV `1.249` for `all7`). Combined with compound-dependent $v_s, \Theta_D$, and magnetic correlations, the small CV of $|\kappa_{xy}/(\kappa_{xx} H)|$ is consistent with *independent-$n_{\mathrm{ch}}$* side-jump scaling (or any other $\kappa_{xy}\propto\kappa_{xx}$ mechanism), and does **not** select side-jump generically over intrinsic or skew scattering.
2. **Pseudogap-onset `p* = 0.23` vertex-jump bounds (`arXiv:2003.00111v2` p. 13 & `arXiv:2007.05088v1` Table I):**
   Because $\kappa_{zz}(0.24)/\kappa_{zz}(0.21) = 1.2/2.9 = 0.4138$ at `20 K`, the required jump in the chiral scattering parameter across $p^*$ scales as $\kappa_{zy} \propto \tau^m \Gamma_{\mathrm{ch}}$ **only when $\Gamma_{\mathrm{ch}}$ (e.g., $n_{\mathrm{ch}}\Delta y_{\mathrm{sj}}$) is decoupled from the change in $\kappa_{zz}$**:
   - At `10 K` (`>= 100×` verbatim on $\kappa_{zy}/T$): intrinsic ($m=0$, or same-disorder side-jump with $\tau^{-1}\propto n_{\mathrm{ch}}$) **`>= 100×`**; independent-$n_{\mathrm{ch}}$ side-jump ($m=1$, same $\kappa_{zz}$ ratio) **`>= 41.4×`**; independent-rate skew ($m=2$) **`>= 17.1×`**.
   - At `20 K` ($|\kappa_{zy}(0.24)| < 0.20\,\mathrm{mW/(K\,m)}$): $m=0$ (or same-disorder side-jump) **`>= 70×`**; independent-$n_{\mathrm{ch}}$ side-jump ($m=1$) **`>= 29.0×`**; independent-rate skew ($m=2$) **`>= 12.0×`**.
3. **Metallic NCCO Thomas–Fermi screening (`arXiv:2310.15892v2`; `x = 0.165`, $a = 3.94\,\text{\AA}, d = c/2 = 6.04\,\text{\AA}, v_s = 3500\,\mathrm{m/s}, T = 22\,\mathrm{K}, q_{\mathrm{th}} = 0.0823\,\text{\AA}^{-1}$):**
   SymPy confirms $q_{\mathrm{TF},2D} = 2/a_B^*$ and $q_{\mathrm{TF},3D}^2 = \frac{4}{\pi} k_F / a_B^*$. Evaluating exact 3D Yukawa and layered-2D Fetter (1974) attenuation $|V_{\mathrm{scr}}/V_{\mathrm{bare}}|^2$ in 80-dps Arb (matching C++17 to `< 1e-12`):
   - Typical ($\epsilon_r = 10, m^* = 2 m_e$; $\lambda_{\mathrm{TF},3D} = 2.36\,\text{\AA}$): 3D Yukawa `1.32e-3` (`758×`), Fetter $q_z d = 0$: `6.67e-4` (`1499×`), Fetter $q_z d = \pi$: **`0.0954` (`10.5×`)**, zone-boundary $q_{\mathrm{BZ}} = \pi/a$: `0.608`.
   - Weakest ($\epsilon_r = 25, m^* = 1 m_e$; $\lambda_{\mathrm{TF},3D} = 5.27\,\text{\AA}$): 3D Yukawa `0.0251` (`39.8×`), Fetter $q_z d = 0$: `0.0137` (`73.0×`), Fetter $q_z d = \pi$: **`0.477` (`2.1×`)**, $q_{\mathrm{BZ}}$: `0.896`.
   - Strongest ($\epsilon_r = 5, m^* = 4 m_e$; $\lambda_{\mathrm{TF},3D} = 1.18\,\text{\AA}$): 3D Yukawa `8.71e-5` (`11,484×`), Fetter $q_z d = 0$: `4.34e-5` (`23,065×`), Fetter $q_z d = \pi$: `0.0101` (`99.0×`).
   Thus metallic screening powerfully suppresses long-range *in-phase* Coulomb tails at $\epsilon_r \le 10$, while leaving quantitative **out-of-phase ($q_z d = \pi$) and short-range core ($q \sim \pi/a$)** loopholes.

---

## 7. What Remains Open for PC-471

1. Microscopic derivation of the universal negative sign and magnitudes of $\kappa_{xy}$ and planar $\kappa_{xy}(H\parallel a, b)$ across LCO, NCO, SCOC, NCCO, and hole-doped cuprates.
2. Whether field-trained magnetic/chiral domain polarization, global monoclinic distortion, or a non-perturbative dynamical defect mechanism generates the observed planar $\kappa_{xy}(H\parallel a) \approx -1.9\,\mathrm{W/(K\,m)}$ in `NCCO x = 0.04` (`arXiv:2310.07696v2`).
3. Whether strongly exchange-enhanced effective gyrotropic couplings $r_{\mathrm{eff}} \gg r_{\mathrm{ion}}$ (`arXiv:2602.21438v2`) or Mangeolle–Knolle Case (c) local TR-breaking defects (`arXiv:2505.09741v2`) arise microscopically from short-range AFM correlations and drop sharply by `>= 12–41×` (side-jump/skew) across `p* = 0.23`.
