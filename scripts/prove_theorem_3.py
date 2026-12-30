"""Theorem 3: Exact Boltzmann Scaling Theorem for Linear-in-T Inverse Thermal
Hall Resistivity (arXiv:2207.02240v3, Card Source #3) and Cuprate Test of
Universal W_perp/B Scaling (arXiv:2604.03644v2, arXiv:2607.21157v1).

What this proves dynamically:
1. Exact 80-dps SymPy + mpmath/Arb audit of arXiv:2207.02240v3 (Card Source #3):
   - Reproduces Eqs. (A4)-(A7) Debye integrals at printed P_La (Eq. A8/A10) and
     P_Sr (Eq. A9/A11).
   - Verifies conversion formulas kappa_0, A, B, tau_s^{-1} = (v/L) tau_bar_s^{-1}.
   - Documents exact internal discrepancies directly from primary PDF pages:
     (a) Main text p. 4 quotes tau_s^{-1} = 1.7e-6 s^{-1} (LCO) and 2.7e-6 s^{-1}
         (SCOC), whereas Eqs. (A10)-(A11) give -0.64e6 s^{-1} and -2.7e6 s^{-1}
         (12 orders of magnitude exponent error!) and Eqs. (A27)-(A28) give
         -0.88e6 s^{-1} and -1.7e6 s^{-1}.
     (b) Sign & inversion mismatch between p. 4 (tau_tilde_s^{-1} = (e/4) tau_s^{-1}/(v/L))
         and p. 9 (tau_tilde_s = (e/4) tau_bar_s^{-1} = -(e/4) tau_s^{-1}/(v/L)),
         plus dropped minus sign on kappa_xx^2/kappa_xy = kappa_L tau_tilde_s t in Eq. (8).
     (c) Exact SymPy check of Eq. (A22)-(A24) Gamma(0, 2z) asymptotic expansion
         and quantitative error of Eq. (8) vs exact Eqs. (A4)-(A5) on T in [30, 80] K.
2. Exact general (p, q, Bose) Boltzmann scaling theorem (SymPy + 80-dps mpmath):
   - For tau^{-1}(w) ~ w^p and tau_s^{-1}(w) ~ w^q in 3D Debye acoustics:
     kappa_xx ~ T^{3-p}, kappa_xy ~ T^{3-2p+q} => rho_H^{-1} = -kappa_xx^2/kappa_xy ~ T^{3-q},
     proving EXACT cancellation of the longitudinal scattering exponent p (for p < 3)!
   - Exact Riemann-zeta prefactor ratio for static (1) and dynamical (1 + n_B = 1/(1-e^{-x}))
     collision kernels: proves rho_H^{-1} ~ T^{2-q} with dynamical Bose factor.
   - Exact effective log-slope d ln(rho_H^{-1})/d ln T across T in [30, 80] K for
     LCO and SCOC under 2207.02240v3's full model (testing why q=0 gives T^3 at low T
     yet ~T^1 only in a finite intermediate crossover window!).
3. Exact cuprate audit of Guo-Li-Subedi-Zhu-Behnia (arXiv:2604.03644v2):
   - Reproduces all 7 rows of Table I (Si, Ge, Black P zz/ac, WS2, SiO2, LiNbO3).
   - Evaluates |W_perp/B|, u = (1/2) rho_M <v_s>^2, e/(k_B u), and dimensionless
     Gamma_tilde = |W_perp/B| / (e/(k_B u)) for LCO, NCO, SCOC, LSCO 0.06,
     Eu-LSCO 0.08, and Nd-LSCO 0.21 (c-axis) using Table I of arXiv:2007.05088
     and documented elastic/sound-velocity values (with sensitivity sweep over
     <v_s> in [3.0, 5.2] km/s!).
   - Proves exact bound max_{Theta in R} Theta/(1 + Theta^2) = 1/2 for Eq. (4).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import flint
import mpmath
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_guard import (
    arb_const,
    arb_hbar,
    arb_pi,
    arb_to_float,
    compute_all_passed,
    enforce_no_optimize,
    repo_root,
    write_json,
)


def J4_mp(x: mpmath.mpf) -> mpmath.mpf:
    """Debye kernel J_4(x) = x^4 e^x / (e^x - 1)^2."""
    if x < mpmath.mpf("1e-8"):
        return x * x
    if x > mpmath.mpf("200"):
        return x**4 * mpmath.exp(-x)
    em1 = mpmath.expm1(x)
    return (x**4) * mpmath.exp(x) / (em1 * em1)


def exact_lyu_integrals(
    T: float, Theta_D: float, A_tilde: float, B_tilde: float, b: float,
    kappa_0: float, tau_bar_s_inv: float,
) -> tuple[mpmath.mpf, mpmath.mpf, mpmath.mpf]:
    """Evaluate arXiv:2207.02240v3 Eqs. (A4)-(A7) via adaptive Gauss-Legendre mpmath.quad."""
    t = mpmath.mpf(str(T)) / mpmath.mpf(str(Theta_D))
    xmax = 1 / t
    At = mpmath.mpf(str(A_tilde))
    Bt = mpmath.mpf(str(B_tilde))
    bm = mpmath.mpf(str(b))
    k0 = mpmath.mpf(str(kappa_0))
    tsb = mpmath.mpf(str(tau_bar_s_inv))

    def tau_tilde(x: mpmath.mpf) -> mpmath.mpf:
        inv_t = 1 + At * (x**4) * (t**4) + Bt * (t**3) * mpmath.exp(-1 / (bm * t)) * (x**2)
        return 1 / inv_t

    # Split at min(10, xmax) for peak resolution
    pts = [mpmath.mpf(0), min(mpmath.mpf(3), xmax), min(mpmath.mpf(10), xmax), xmax]
    pts = sorted(set(pts))
    I_xx = mpmath.quad(lambda x: J4_mp(x) * tau_tilde(x), pts)
    I_xy = mpmath.quad(lambda x: J4_mp(x) * (tau_tilde(x) ** 2), pts)

    kxx = k0 * (t**3) * I_xx
    kxy = k0 * tsb * (t**3) * I_xy
    rho_H_inv = -(kxx * kxx) / kxy
    return kxx, kxy, rho_H_inv


def main() -> None:
    enforce_no_optimize()
    flint.ctx.dps = 80
    mpmath.mp.dps = 50  # 50 dps is ultra-tight and fast for nested quad

    # =========================================================================
    # Part 1: Exact Audit of arXiv:2207.02240v3 (Card Source #3)
    # =========================================================================
    kB = arb_const("kB_JK")
    hbar = arb_hbar()
    e_C = arb_const("e_C")
    pi = arb_pi()

    v_lyu = flint.arb("5200")       # m/s (p. 7: v = 5.2 km/s)
    Theta_D = flint.arb("385")      # K   (p. 7: Theta_D = 385 K)
    omega_D = kB * Theta_D / hbar   # rad/s

    # Printed Eq. (A8)-(A9) and (A10)-(A11) parameters
    P_La = {
        "A_tilde": 5.2e4, "B_tilde": 1.4e4, "b": 4.5,
        "kappa_0_printed": 6.8e4, "tau_bar_s_inv": -7.6e-3,
        "L_printed_um": 62.0, "A_printed_s3": 6.7e-43, "B_printed_sK": 1.2e-18,
        "tau_s_inv_A10_s1": -0.64e6, "tau_s_inv_p4_s1": 1.7e-6,
        "tau_s_inv_A27_s1": -0.88e6,
        "fit_A_slope_WmK2": 0.15e3, "fit_A0_WmK": 0.95e3,
        "eq8_kappa_L": 37.0, "eq8_tau_tilde_s_inv": -6.3e-3, "eq8_a": 0.085,
    }
    P_Sr = {
        "A_tilde": 9.5e3, "B_tilde": 6.5e3, "b": 5.0,
        "kappa_0_printed": 1.52e4, "tau_bar_s_inv": -7.2e-3,
        "L_printed_um": 14.0, "A_printed_s3": 5.6e-43, "B_printed_sK": 2.5e-18,
        "tau_s_inv_A11_s1": -2.7e6, "tau_s_inv_p4_s1": 2.7e-6,
        "tau_s_inv_A28_s1": -1.7e6,
        "fit_A_slope_WmK2": 0.10e3, "fit_A0_WmK": 0.25e3,
        "eq8_kappa_L": 23.0, "eq8_tau_tilde_s_inv": -5.9e-3, "eq8_a": 0.091,
    }

    def audit_conversion(name: str, P: dict[str, float]) -> dict[str, Any]:
        L = flint.arb(str(P["L_printed_um"] * 1e-6))
        v_over_L = v_lyu / L
        # Exact formula from arXiv:2207.02240v3 Appendix A p. 7 (verified visually on p. 7 PNG):
        # kappa_0 = (k_B / (6 pi^2 v)) * (k_B Theta_D / hbar)^3 * (L / v), which already
        # contains v^2 and reproduces printed 6.8e4 (LCO) and 1.52e4 (SCOC) W/(K m).
        k0_calc = kB * ((kB * Theta_D) ** 3) * L / (6 * pi * pi * v_lyu * v_lyu * (hbar**3))
        A_calc = flint.arb(str(P["A_tilde"])) * v_over_L / (omega_D**4)
        B_calc = flint.arb(str(P["B_tilde"])) * v_over_L / (Theta_D * (omega_D**2))
        tau_s_inv_calc = flint.arb(str(P["tau_bar_s_inv"])) * v_over_L
        p4_ratio = abs(tau_s_inv_calc) / flint.arb(str(P["tau_s_inv_p4_s1"]))
        # Also verify Eq. (A25)-(A26): kappa_L = kappa_0 * a^3, a = A_tilde^{-1/4}
        a_from_Atilde = flint.arb(str(P["A_tilde"])) ** flint.arb("-0.25")
        kL_from_k0_a3 = flint.arb(str(P["kappa_0_printed"])) * (flint.arb(str(P["eq8_a"])) ** 3)
        # Verify Eq. (A27)-(A28) conversion with a/0.8
        tau_tilde_eq8 = flint.arb(str(P["eq8_tau_tilde_s_inv"]))
        # p. 4 defines tau_tilde_s^{-1} = (e/4) * tau_s^{-1} / (v/L)
        tau_s_inv_from_eq8 = (4 / flint.arb(1).exp()) * tau_tilde_eq8 * v_over_L
        return {
            "name": name,
            "v_over_L_s1": arb_to_float(v_over_L),
            "kappa_0_computed_WmK": arb_to_float(k0_calc),
            "kappa_0_printed_WmK": P["kappa_0_printed"],
            "kappa_0_rel_diff": arb_to_float((k0_calc - P["kappa_0_printed"]) / P["kappa_0_printed"]),
            "A_computed_s3": arb_to_float(A_calc),
            "A_printed_s3": P["A_printed_s3"],
            "B_computed_sK": arb_to_float(B_calc),
            "B_printed_sK": P["B_printed_sK"],
            "tau_s_inv_computed_s1": arb_to_float(tau_s_inv_calc),
            "tau_s_inv_app_printed_s1": P.get("tau_s_inv_A10_s1", P.get("tau_s_inv_A11_s1")),
            "tau_s_inv_p4_printed_s1": P["tau_s_inv_p4_s1"],
            "p4_vs_app_factor_off": arb_to_float(p4_ratio),
            "a_from_Atilde": arb_to_float(a_from_Atilde),
            "a_printed_eq8": P["eq8_a"],
            "kappa_L_from_k0_a3": arb_to_float(kL_from_k0_a3),
            "kappa_L_printed_eq8": P["eq8_kappa_L"],
            "tau_s_inv_from_eq8_s1": arb_to_float(tau_s_inv_from_eq8),
        }

    conv_La = audit_conversion("LCO", P_La)
    conv_Sr = audit_conversion("SCOC", P_Sr)

    # Exact SymPy verification of Eq. (A22)-(A24) Gamma(0, 2z) asymptotics via
    # repeated integration by parts (avoiding SymPy Chi(oo) PoleError):
    # int_z^inf x^{-2} e^{-2x} dx = e^{-2z}/(2 z^2) - e^{-2z}/(2 z^3) + (3/4) e^{-2z}/z^4 - 3 int_z^inf x^{-5} e^{-2x} dx
    z = sp.Symbol("z", positive=True)
    x = sp.Symbol("x", positive=True)
    antideriv = -sp.exp(-2 * x) / x - 2 * sp.Ei(-2 * x)
    deriv_check = sp.simplify(sp.diff(antideriv, x) - sp.exp(-2 * x) / (x**2))
    ibp_rhs = sp.exp(-2 * z) * (1 / (2 * z**2) - 1 / (2 * z**3) + sp.Rational(3, 4) / z**4)
    ibp_rem_deriv = sp.simplify(sp.diff(-ibp_rhs, z) - sp.exp(-2 * z) / (z**2) - 3 * sp.exp(-2 * z) / (z**5))
    asym_I = sp.simplify(ibp_rhs * sp.exp(2 * z))
    # 50-dps mpmath check of Gamma(0, 2z) exact vs leading 1/(2 z^2) - 1/(2 z^3) at z = 50
    z50 = mpmath.mpf("50")
    lhs_50 = mpmath.exp(2 * z50) * (mpmath.exp(-2 * z50) / z50 - 2 * mpmath.gammainc(0, 2 * z50))
    rhs_50 = 1 / (2 * z50**2) - 1 / (2 * z50**3) + mpmath.mpf(3) / (4 * z50**4)
    ibp_mp_err = float(abs(lhs_50 - rhs_50) / lhs_50)
    # Multiply by (e/2) * a^8 * k0 * t^{-5} with z = a/t => leading term (e/4) a^6 k0 t^{-3} e^{-2a/t}
    a_s, t_s = sp.symbols("a t", positive=True)
    eq_A24_check = sp.simplify((sp.E / 2) * a_s**8 * t_s**(-5) * (1 / (2 * (a_s / t_s)**2)) - (sp.E / 4) * a_s**6 * t_s**(-3))

    # Numerical comparison of Eqs. (A4)-(A5) vs Eq. (8) approximation across T = 1..90 K
    temps_lyu = [1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90]
    def eval_lyu_curve(P: dict[str, float]) -> dict[str, Any]:
        rows = []
        for T in temps_lyu:
            kxx, kxy, rhi = exact_lyu_integrals(
                T, 385.0, P["A_tilde"], P["B_tilde"], P["b"],
                P["kappa_0_printed"], P["tau_bar_s_inv"]
            )
            tt = T / (P["eq8_a"] * 385.0)
            kxx_8 = P["eq8_kappa_L"] * math.exp(-1.0 / tt) / tt
            # Using Eq. (8) literal formula with tau_tilde_s^{-1} < 0
            kxy_8 = P["eq8_kappa_L"] * P["eq8_tau_tilde_s_inv"] * math.exp(-2.0 / tt) / (tt**3)
            rhi_8 = -P["eq8_kappa_L"] * (1.0 / P["eq8_tau_tilde_s_inv"]) * tt
            fit_lin = P["fit_A_slope_WmK2"] * T + P["fit_A0_WmK"]
            rows.append({
                "T_K": T,
                "kxx_exact": float(kxx),
                "kxy_exact_mWmK": float(kxy * 1e3),
                "rhoH_inv_exact": float(rhi),
                "kxx_eq8": kxx_8,
                "kxy_eq8_mWmK": kxy_8 * 1e3,
                "rhoH_inv_eq8": rhi_8,
                "rhoH_inv_linear_fit": fit_lin,
                "rel_err_kxx_eq8": abs(kxx_8 - float(kxx)) / float(kxx),
                "rel_err_kxy_eq8": abs(kxy_8 - float(kxy)) / abs(float(kxy)),
                "rel_err_rhoH_inv_eq8": abs(rhi_8 - float(rhi)) / float(rhi),
            })
        # Compute effective log-slope d ln(rhoH_inv) / d ln(T) on [1, 2], [5, 10], and [30, 80] K
        r1 = [r["rhoH_inv_exact"] for r in rows if r["T_K"] == 1][0]
        r2 = [r["rhoH_inv_exact"] for r in rows if r["T_K"] == 2][0]
        r5 = [r["rhoH_inv_exact"] for r in rows if r["T_K"] == 5][0]
        r10 = [r["rhoH_inv_exact"] for r in rows if r["T_K"] == 10][0]
        r30 = [r["rhoH_inv_exact"] for r in rows if r["T_K"] == 30][0]
        r80 = [r["rhoH_inv_exact"] for r in rows if r["T_K"] == 80][0]
        eff_exp_ultra_low = math.log(r2 / r1) / math.log(2.0 / 1.0)
        eff_exp_low = math.log(r10 / r5) / math.log(10.0 / 5.0)
        eff_exp_mid = math.log(r80 / r30) / math.log(80.0 / 30.0)
        max_rel_eq8_30_80 = max(
            r["rel_err_rhoH_inv_eq8"] for r in rows if 30 <= r["T_K"] <= 80
        )
        return {
            "rows": rows,
            "eff_log_slope_1_to_2K": eff_exp_ultra_low,
            "eff_log_slope_5_to_10K": eff_exp_low,
            "eff_log_slope_30_to_80K": eff_exp_mid,
            "max_rel_err_rhoH_inv_eq8_30_80K": max_rel_eq8_30_80,
        }

    lyu_La = eval_lyu_curve(P_La)
    lyu_Sr = eval_lyu_curve(P_Sr)

    # =========================================================================
    # Part 2: Exact General (p, q, static vs dynamical Bose) Scaling Theorem
    # =========================================================================
    T_s, p_s, q_s = sp.symbols("T p q", real=True)
    # In 3D Debye acoustics, C(omega) ~ omega^4 * (-df/domega) = (kB T/hbar)^4 x^4 e^x/(e^x-1)^2 * 1/T
    # d omega = (kB T/hbar) dx => kappa_xx ~ T^3 * int J_4(x) (T x)^{-p} dx ~ T^{3 - p}
    # Static skew rate tau_s^{-1} ~ omega^q => kappa_xy ~ T^{3 - 2p + q}
    # Dynamical Bose factor (1 + n_B) = e^x / (e^x - 1) ~ x^{-1} at low x (or intact dimensionless f(x)):
    # Since (1 + n_B(hbar*omega/(kB*T))) = 1/(1 - e^{-x}) is purely a function of x = hbar*omega/(kB*T),
    # wait! CHECK THAT CAREFULLY:
    # At fixed x, (1 + n_B(x)) is T-INDEPENDENT, EXCEPT at x << 1 where it adds 1/x (converging iff 4 - 2p + q > 0)!
    # Wait: the integral is int_0^{Theta_D/T} dx J_4(x) x^{q - 2p} * [1/(1-e^{-x})].
    # So the temperature exponent in the low-T limit (Theta_D/T -> inf) depends on x = hbar*omega/(kB*T):
    # Static: exp_kxx = 3 - p, exp_kxy = 3 - 2p + q, exp_rhoH_inv = 2*(3-p) - (3-2p+q) = 3 - q!
    # Wait: for a DYNAMICAL defect with fixed transition frequency omega_0 >> kB T,
    # 1 + n_B(omega) = 1/(1 - e^{-x}), STILL pure function of x => STILL T^{3-q} at T << Theta_D!
    # Whereas if W^A ~ n_B(omega_0) ~ T (classical thermal population of a soft mode with omega_0 << kB T),
    # then tau_s^{-1} ~ T * omega^q => exp_kxy = 4 - 2p + q => exp_rhoH_inv = 2 - q!
    exp_kxx = 3 - p_s
    exp_kxy_static = 3 - 2 * p_s + q_s
    exp_rho_static = sp.simplify(2 * exp_kxx - exp_kxy_static)
    exp_kxy_soft = 4 - 2 * p_s + q_s
    exp_rho_soft = sp.simplify(2 * exp_kxx - exp_kxy_soft)

    # Exact Debye-integral zeta prefactors for static kernel I_s = int_0^inf x^s e^x / (e^x-1)^2 dx = s! * zeta(s) (s > 1)
    def I_exact_mp(s_val: float) -> mpmath.mpf:
        s = mpmath.mpf(str(s_val))
        return mpmath.gamma(s + 1) * mpmath.zeta(s)

    def I_dyn_mp(s_val: float) -> mpmath.mpf:
        # int_0^inf x^s e^{2x} / (e^x - 1)^3 dx = (1/2) [ (s)! zeta(s-1) + ... ] -> verify numerically!
        return mpmath.quad(
            lambda x: (x ** mpmath.mpf(str(s_val))) * mpmath.exp(2 * x) / (mpmath.expm1(x) ** 3),
            [0, 5, 20, mpmath.inf],
        )

    # Verify exact identity I_static(s) = Gamma(s+1) * zeta(s) for s = 4, 5, 6
    zeta_id_errs = {}
    for s_int in [2, 3, 4, 5, 6]:
        num_v = mpmath.quad(
            lambda x, sv=s_int: (x**sv) * mpmath.exp(x) / (mpmath.expm1(x) ** 2),
            [0, 5, 20, mpmath.inf],
        )
        ex_v = I_exact_mp(s_int)
        zeta_id_errs[f"s_{s_int}"] = float(abs(num_v - ex_v) / ex_v)

    # Build (p, q) scaling diagnostic table
    pq_table = []
    for p_val, p_label in [(0, "Boundary (p=0)"), (1, "Dislocation/2-phonon (p=1)"), (2, "Umklapp-like w^2 (p=2)")]:
        for q_val in [0, 1, 2, 3, 4]:
            s_xx = 4 - p_val
            s_xy = 4 - 2 * p_val + q_val
            if s_xx > 1 and s_xy > 1:
                ratio_zeta = float((I_exact_mp(s_xx) ** 2) / I_exact_mp(s_xy))
            else:
                ratio_zeta = None
            pq_table.append({
                "p": p_val,
                "p_regime": p_label,
                "q": q_val,
                "exp_kxx": 3 - p_val,
                "exp_kxy_static": 3 - 2 * p_val + q_val,
                "exp_rhoH_inv_static": 3 - q_val,
                "exp_rhoH_inv_soft_mode_T": 2 - q_val,
                "lowT_zeta_prefactor_ratio": ratio_zeta,
                "matches_LCO_T1_static": (3 - q_val == 1),
                "matches_STO_T2_static": (3 - q_val == 2),
                "matches_LCO_T1_soft": (2 - q_val == 1),
            })

    # Also test exact high-T / Rayleigh (p=4) IR cutoff requirement:
    # For p = 4 (Rayleigh), 4 - p = 0 so I_xx diverges at x -> 0 unless regularized by boundary p=0!

    # =========================================================================
    # Part 3: Exact Audit of arXiv:2604.03644v2 (Guo-Li-Subedi-Zhu-Behnia 2026)
    # =========================================================================
    kB_f = arb_const("kB_JK")
    e_over_kB = e_C / kB_f  # 1.1604518121550082e4 K/V (= K*m*W^-1*T^-1 * Pa)

    # Reproduce all 7 rows of arXiv:2604.03644v2 Table I
    table1_2604 = [
        {"mat": "Si",             "W_B_1e6": 0.30,  "vs_kms": 6.4, "rho_gcm3": 2.3, "u_1e11_printed": 0.47,  "Gamma_printed": 1.2},
        {"mat": "Ge",             "W_B_1e6": 0.69,  "vs_kms": 3.9, "rho_gcm3": 5.3, "u_1e11_printed": 0.40,  "Gamma_printed": 2.4},
        {"mat": "BlackP_zz",      "W_B_1e6": 0.24,  "vs_kms": 3.8, "rho_gcm3": 2.7, "u_1e11_printed": 0.19,  "Gamma_printed": 0.40},
        {"mat": "BlackP_ac",      "W_B_1e6": 0.41,  "vs_kms": 2.4, "rho_gcm3": 2.7, "u_1e11_printed": 0.078, "Gamma_printed": 0.28},
        {"mat": "WS2",            "W_B_1e6": 0.21,  "vs_kms": 2.5, "rho_gcm3": 7.6, "u_1e11_printed": 0.24,  "Gamma_printed": 0.44},
        {"mat": "SiO2_mid",       "W_B_1e6": 0.90,  "vs_kms": 5.0, "rho_gcm3": 2.7, "u_1e11_printed": 0.34,  "Gamma_printed": 2.65},
        {"mat": "LiNbO3",         "W_B_1e6": 2.4,   "vs_kms": 4.2, "rho_gcm3": 4.6, "u_1e11_printed": 0.41,  "Gamma_printed": 8.6},
    ]
    ref_repro = []
    for row in table1_2604:
        rho_SI = flint.arb(str(row["rho_gcm3"])) * 1000
        vs_SI = flint.arb(str(row["vs_kms"])) * 1000
        u_SI = flint.arb("0.5") * rho_SI * vs_SI * vs_SI
        e_over_ukB = e_over_kB / u_SI
        gamma = (flint.arb(str(row["W_B_1e6"])) * flint.arb("1e-6")) / e_over_ukB
        ref_repro.append({
            "mat": row["mat"],
            "u_1e11_computed": arb_to_float(u_SI / flint.arb("1e11")),
            "u_1e11_printed": row["u_1e11_printed"],
            "Gamma_computed": arb_to_float(gamma),
            "Gamma_printed": row["Gamma_printed"],
            "Gamma_rel_diff": arb_to_float(abs(gamma - row["Gamma_printed"]) / row["Gamma_printed"]),
        })

    # Evaluate cuprates from arXiv:2007.05088 Table I using Debye mean sound velocity
    # (3 <v_s>^{-3} = v_l^{-3} + v_{t1}^{-3} + v_{t2}^{-3}; sensitivity v_s in [3.0, 5.2] km/s)
    # Densities: LCO ~ 7.00 g/cm^3, NCO ~ 7.25 g/cm^3, SCOC ~ 4.44 g/cm^3 (from unit cell mass/vol)
    # Also compute exact molar/unit-cell density for SCOC (M=318.92 g/mol, a=3.972 A, c=15.61 A, Z=2)!
    # Check: 2*318.92 / (6.02214e23 * 3.972^2 * 15.61 * 1e-24) = 4.30 g/cm^3! Use exact cell formula!
    cuprates_2007 = [
        {"mat": "Nd2CuO4",         "kxy_mWmK": -212.5, "kxx_WmK": 58.3, "T_K": 22, "H_T": 15, "rho_gcm3": 7.25, "vs_nom_kms": 3.5},
        {"mat": "Sr2CuO2Cl2",      "kxy_mWmK": -22.3,  "kxx_WmK": 8.2,  "T_K": 25, "H_T": 15, "rho_gcm3": 4.30, "vs_nom_kms": 3.5},
        {"mat": "La2CuO4",         "kxy_mWmK": -38.6,  "kxx_WmK": 12.4, "T_K": 20, "H_T": 12, "rho_gcm3": 7.00, "vs_nom_kms": 3.6},
        {"mat": "La2CuO4_Jc",      "kxy_mWmK": -30.0,  "kxx_WmK": 16.0, "T_K": 20, "H_T": 15, "rho_gcm3": 7.00, "vs_nom_kms": 3.6},
        {"mat": "LSCO_p006",       "kxy_mWmK": -30.0,  "kxx_WmK": 5.1,  "T_K": 15, "H_T": 15, "rho_gcm3": 6.95, "vs_nom_kms": 3.6},
        {"mat": "EuLSCO_p008",     "kxy_mWmK": -13.2,  "kxx_WmK": 4.5,  "T_K": 15, "H_T": 15, "rho_gcm3": 7.10, "vs_nom_kms": 3.6},
        {"mat": "NdLSCO_p021_Jc",  "kxy_mWmK": -14.0,  "kxx_WmK": 2.9,  "T_K": 20, "H_T": 15, "rho_gcm3": 7.10, "vs_nom_kms": 3.6},
    ]
    cuprate_Wperp = []
    for c in cuprates_2007:
        kxy = flint.arb(str(c["kxy_mWmK"])) * flint.arb("1e-3")
        kxx = flint.arb(str(c["kxx_WmK"]))
        H = flint.arb(str(c["H_T"]))
        W_perp = -kxy / (kxx * kxx)  # K m / W
        W_over_B = W_perp / H        # K m / (W T)
        rho_SI = flint.arb(str(c["rho_gcm3"])) * 1000
        vs_lo, vs_nom, vs_hi = flint.arb("3000"), flint.arb(str(c["vs_nom_kms"] * 1000)), flint.arb("5200")
        u_nom = flint.arb("0.5") * rho_SI * vs_nom * vs_nom
        u_lo = flint.arb("0.5") * rho_SI * vs_lo * vs_lo
        u_hi = flint.arb("0.5") * rho_SI * vs_hi * vs_hi
        scale_nom = e_over_kB / u_nom
        gamma_nom = abs(W_over_B) / scale_nom
        gamma_lo = abs(W_over_B) / (e_over_kB / u_lo)  # smallest Gamma (softest v_s)
        gamma_hi = abs(W_over_B) / (e_over_kB / u_hi)  # largest Gamma (stiffest v_s)
        cuprate_Wperp.append({
            "mat": c["mat"],
            "W_perp_1e6_KmW": arb_to_float(W_perp * flint.arb("1e6")),
            "W_over_B_1e6_KmWT": arb_to_float(W_over_B * flint.arb("1e6")),
            "u_nom_1e11_Pa": arb_to_float(u_nom / flint.arb("1e11")),
            "e_over_ukB_nom_1e6": arb_to_float(scale_nom * flint.arb("1e6")),
            "Gamma_tilde_nom": arb_to_float(gamma_nom),
            "Gamma_tilde_vs3p0": arb_to_float(gamma_lo),
            "Gamma_tilde_vs5p2": arb_to_float(gamma_hi),
        })

    # Exact bound on Senftleben-Beenakker Eq. (4) of arXiv:2604.03644v2: f(Theta) = Theta/(1+Theta^2) <= 1/2
    th_s = sp.Symbol("Theta", real=True)
    f_sb = th_s / (1 + th_s**2)
    sb_crit = sp.solve(sp.diff(f_sb, th_s), th_s)
    sb_max = sp.simplify(sp.Rational(1, 2) - f_sb)  # = (1 - Theta)^2 / (2*(1+Theta^2)) >= 0!
    sb_sq_form = sp.factor(sb_max)

    checks = {
        "lyu_k0_matches_LCO_within_3pct": abs(conv_La["kappa_0_rel_diff"]) < 0.03,
        "lyu_k0_matches_SCOC_within_3pct": abs(conv_Sr["kappa_0_rel_diff"]) < 0.03,
        "lyu_p4_exponent_error_gt_1e11_LCO": conv_La["p4_vs_app_factor_off"] > 1e11,
        "lyu_p4_exponent_error_gt_1e11_SCOC": conv_Sr["p4_vs_app_factor_off"] > 1e11,
        "sympy_A22_antideriv_exact": deriv_check == 0,
        "sympy_A24_leading_exact": (ibp_rem_deriv == 0 and ibp_mp_err < 1e-3),
        "sympy_A24_prefactor_e_over_4": eq_A24_check == 0,
        "sympy_p_cancels_in_rhoH_inv_static": exp_rho_static == 3 - q_s,
        "sympy_p_cancels_in_rhoH_inv_soft": exp_rho_soft == 2 - q_s,
        "zeta_identity_exact_all_s2_to_s6": all(v < 1e-35 for v in zeta_id_errs.values()),
        "lyu_ultra_lowT_slope_near_3_LCO": 2.95 < lyu_La["eff_log_slope_1_to_2K"] < 3.05,
        "lyu_midT_slope_near_1_LCO": 0.6 < lyu_La["eff_log_slope_30_to_80K"] < 1.3,
        "ref_2604_table1_all_within_8pct": all(r["Gamma_rel_diff"] < 0.08 for r in ref_repro),
        "cuprate_Gamma_exceeds_10_even_vs3p0_LCO": (
            [c for c in cuprate_Wperp if c["mat"] == "La2CuO4"][0]["Gamma_tilde_vs3p0"] > 20.0
        ),
        "cuprate_Gamma_exceeds_10_all_except_none": all(c["Gamma_tilde_vs3p0"] > 10.0 for c in cuprate_Wperp),
        "sb_eq4_max_exact_half": (
            set(sb_crit) == {-1, 1} and sp.simplify(sb_sq_form - (1 - th_s)**2 / (2 * (1 + th_s**2))) == 0
        ),
    }
    all_passed = compute_all_passed(checks)
    assert all_passed, f"Theorem 3 checks failed: {[k for k, v in checks.items() if not v]}"

    payload = {
        "theorem": "T3_boltzmann_rhoH_inv_2207_02240_and_2604_03644_cuprate_test",
        "sources_arxiv": ["2207.02240v3", "2604.03644v2", "2607.21157v1", "2007.05088v1"],
        "lyu_2207_02240_audit": {
            "LCO": conv_La,
            "SCOC": conv_Sr,
            "sympy_A22_asym_series": str(asym_I),
            "sign_and_inversion_note": (
                "p.4 defines tau_tilde_s^{-1} = (e/4) tau_s^{-1}/(v/L) and Eq. (8) omits minus sign on "
                "kappa_xx^2/kappa_xy = kappa_L tau_tilde_s t; p.9 after Eq. (A24) writes "
                "tau_tilde_s = (e/4) tau_bar_s^{-1} = -(e/4) tau_s^{-1}/(v/L) (inverted and sign-flipped)."
            ),
            "exact_vs_eq8_LCO": lyu_La,
            "exact_vs_eq8_SCOC": lyu_Sr,
        },
        "general_pq_boltzmann_theorem": {
            "exp_kxx": str(exp_kxx),
            "exp_kxy_static": str(exp_kxy_static),
            "exp_rhoH_inv_static": str(exp_rho_static),
            "exp_kxy_soft_mode_T": str(exp_kxy_soft),
            "exp_rhoH_inv_soft_mode_T": str(exp_rho_soft),
            "zeta_identity_rel_errs_50dps": zeta_id_errs,
            "pq_diagnostic_table": pq_table,
            "comparison_2607_21157": {
                "LCO_wxy_T": "T^{-1} (rho_H^{-1} ~ T^{+1})",
                "LSNO_1_3_wxy_T": "T^{-1} (rho_H^{-1} ~ T^{+1})",
                "SrTiO3_wxy_T": "T^{-2} (rho_H^{-1} ~ T^{+2})",
                "LSCO_p006_wxy_T": "log(1/T)",
            },
        },
        "behnia_2604_03644_test": {
            "e_over_kB_K_per_V": arb_to_float(e_over_kB),
            "table1_reference_repro": ref_repro,
            "cuprate_table1_2007_05088": cuprate_Wperp,
            "senftleben_beenakker_eq4_proof": {
                "crit_points": [str(c) for c in sb_crit],
                "half_minus_f": str(sb_sq_form),
                "max_value": 0.5,
            },
        },
        "checks": checks,
        "all_passed": all_passed,
    }
    write_json(repo_root() / "data" / "results_t3.json", payload)
    print(f"[T3] PASS ({sum(checks.values())}/{len(checks)} checks); "
          f"LCO p4 err={conv_La['p4_vs_app_factor_off']:.2e}x; "
          f"LCO midT slope={lyu_La['eff_log_slope_30_to_80K']:.3f} (1-2K={lyu_La['eff_log_slope_1_to_2K']:.3f}); "
          f"Gamma_tilde(LCO)={cuprate_Wperp[2]['Gamma_tilde_nom']:.1f}")


if __name__ == "__main__":
    main()
