"""Theorem 5: Cross-Compound Scaling Tests (arXiv:2007.05088 Table I),
p* = 0.23 Pseudogap-Onset Vertex Bounds (arXiv:2003.00111), and Exact 3D /
Layered-2D Thomas-Fermi Screening Suppression in Metallic NCCO (arXiv:2310.15892v2).

What this proves dynamically (SymPy + 80-dps python-flint Arb):
1. Part A — Cross-compound scaling discriminator across all 7 nonzero cuprate
   entries in arXiv:2007.05088 Table I (visually verified from p. 20 PNG):
   Tests exact spreads (max/min) and coefficients of variation (CV) of:
   - Pure intrinsic scaling:    |kappa_xy / H|           (tau^0)
   - Side-jump (indep. n_ch):   |kappa_xy / (kappa_xx H)| (tau^0 ONLY if chiral-scatterer
                                density n_ch is independent of total lifetime tau and
                                constant across compounds; if the same disorder sets
                                both tau^{-1} ~ n_ch and kappa_xy^sj ~ n_ch * tau,
                                side-jump kappa_xy is tau^0 and falls in |kappa_xy / H|!)
   - Skew-scattering scaling:   |kappa_xy / (kappa_xx^2 H)| = |rho_H / H| (tau^0)
   Evaluated separately for (i) the 3 undoped Mott insulators (NCO, SCOC, LCO)
   and (ii) all 7 cuprate rows (including LSCO 0.06, Eu-LSCO 0.08, LCO c-axis,
   Nd-LSCO 0.21 c-axis).
2. Part B — Exact mechanism-dependent p* = 0.23 jump lower bounds from
   arXiv:2003.00111 (p. 13: |kappa_zy/T| < 0.01 mW/K^2 m at p=0.24 vs p=0.21,
   >= 100x jump at T = 10 K) and arXiv:2007.05088 Table I (at T = 20 K:
   Nd-LSCO p=0.21 kappa_zz = 2.9 W/Km, p=0.24 kappa_zz = 1.2 W/Km):
   - Intrinsic vertex jump:  R_intr >= 100x (10 K) / >= 70x (20 K at |kzy|<0.2 mW/Km)
   - Side-jump vertex jump:  R_sj   = R_intr * (kzz_024 / kzz_021)
   - Skew vertex jump:       R_skew = R_intr * (kzz_024 / kzz_021)^2
   Plus exact verification of the Wiedemann-Franz electronic bound in Nd-LSCO p=0.24
   (rho_zz / rho_xx ~ 250 -> L_0 sigma_zy < 0.01 mW/K^2 m).
3. Part C — Exact 3D Yukawa and layered-2D Fetter (1974) Thomas-Fermi screening
   suppression of long-range charged-defect Coulomb potentials in metallic NCCO
   (x = 0.16, 0.17, arXiv:2310.15892v2, where negative phononic kappa_xy ~ -600 mW/Km
   persists at 15 T, 22-25 K):
   - Exact SymPy derivation of 2D TF wavevector q_TF,2D = 2 / a_B* and 3D TF
     q_TF,3D = sqrt(3 n e^2 / (2 eps_0 eps_r E_F)).
   - Exact 80-dps Arb sweep over eps_r in {5, 10, 15, 25}, m*/m_e in {1, 2, 3, 4},
     T in {15, 22, 30} K, and q_z d in {0, pi/2, pi} (in-phase vs out-of-phase!).
   - Computes exact potential-squared attenuation |V_scr(q, q_z)/V_bare(q, q_z)|^2
     at thermal acoustic wavevector q_th = k_B T / (hbar v_s), AND the exact
     critical short-range cutoff r_c = 1/q_TF escaping metallic screening!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import flint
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


def stats_summary(vals: list[flint.arb]) -> dict[str, float]:
    n = flint.arb(len(vals))
    mean = sum(vals, flint.arb(0)) / n
    var = sum(((v - mean) ** 2 for v in vals), flint.arb(0)) / n
    std = var.sqrt()
    cv = std / mean
    fvals = [arb_to_float(v) for v in vals]
    vmin, vmax = min(fvals), max(fvals)
    return {
        "min": vmin,
        "max": vmax,
        "max_over_min": vmax / vmin,
        "mean": arb_to_float(mean),
        "cv": arb_to_float(cv),
    }


def main() -> None:
    enforce_no_optimize()
    flint.ctx.dps = 80

    # =========================================================================
    # Part A: Cross-compound scaling discriminator (arXiv:2007.05088 Table I, p. 20 PNG)
    # =========================================================================
    rows_2007 = [
        {"mat": "Nd2CuO4",        "p": 0.00, "kxy_mWmK": "212.5", "kxx_WmK": "58.3", "angle_pct_printed": "0.37", "T_K": 22, "H_T": "15", "mott": True},
        {"mat": "Sr2CuO2Cl2",     "p": 0.00, "kxy_mWmK": "22.3",  "kxx_WmK": "8.2",  "angle_pct_printed": "0.26", "T_K": 25, "H_T": "15", "mott": True},
        {"mat": "La2CuO4",        "p": 0.00, "kxy_mWmK": "38.6",  "kxx_WmK": "12.4", "angle_pct_printed": "0.30", "T_K": 20, "H_T": "12", "mott": True},
        {"mat": "La2CuO4_Jc",     "p": 0.00, "kxy_mWmK": "30.0",  "kxx_WmK": "16.0", "angle_pct_printed": "0.2",  "T_K": 20, "H_T": "15", "mott": False},
        {"mat": "LSCO_p006",      "p": 0.06, "kxy_mWmK": "30.0",  "kxx_WmK": "5.1",  "angle_pct_printed": "0.58", "T_K": 15, "H_T": "15", "mott": False},
        {"mat": "EuLSCO_p008",    "p": 0.08, "kxy_mWmK": "13.2",  "kxx_WmK": "4.5",  "angle_pct_printed": "0.29", "T_K": 15, "H_T": "15", "mott": False},
        {"mat": "NdLSCO_p021_Jc", "p": 0.21, "kxy_mWmK": "14.0",  "kxx_WmK": "2.9",  "angle_pct_printed": "0.48", "T_K": 20, "H_T": "15", "mott": False},
    ]

    computed_rows = []
    for r in rows_2007:
        kxy_W = flint.arb(r["kxy_mWmK"]) * flint.arb("1e-3")
        kxx_W = flint.arb(r["kxx_WmK"])
        H = flint.arb(r["H_T"])
        angle_pct = (kxy_W / kxx_W) * 100
        kxy_H = kxy_W / H
        angle_H = (kxy_W / kxx_W) / H
        rhoH = kxy_W / (kxx_W * kxx_W)
        rhoH_H = rhoH / H
        computed_rows.append({
            "mat": r["mat"],
            "p": r["p"],
            "mott_in_plane": r["mott"],
            "kxx_WmK": arb_to_float(kxx_W),
            "kxy_mWmK": float(r["kxy_mWmK"]),
            "H_T": float(r["H_T"]),
            "T_K": r["T_K"],
            "angle_pct_exact": arb_to_float(angle_pct),
            "angle_pct_printed": float(r["angle_pct_printed"]),
            "kxy_over_H_mWmKT": arb_to_float(kxy_H * 1000),
            "angle_over_H_1e4_invT": arb_to_float(angle_H * 10000),
            "rhoH_1e6_KmW": arb_to_float(rhoH * flint.arb("1e6")),
            "rhoH_over_H_1e6_KmWT": arb_to_float(rhoH_H * flint.arb("1e6")),
            "_kxx": kxx_W, "_kxy": kxy_W, "_kxyH": kxy_H, "_angH": angle_H, "_rhoH": rhoH, "_rhoHH": rhoH_H,
        })

    def group_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(subset),
            "kxx": stats_summary([x["_kxx"] for x in subset]),
            "kxy": stats_summary([x["_kxy"] for x in subset]),
            "kxy_over_H_intrinsic": stats_summary([x["_kxyH"] for x in subset]),
            "angle_over_H_sidejump": stats_summary([x["_angH"] for x in subset]),
            "rhoH_over_H_skew": stats_summary([x["_rhoHH"] for x in subset]),
        }

    mott3 = [x for x in computed_rows if x["mott_in_plane"]]
    stats_mott3 = group_stats(mott3)
    stats_all7 = group_stats(computed_rows)

    # Strip internal arb objects before JSON serialization
    clean_rows = [{k: v for k, v in x.items() if not k.startswith("_")} for x in computed_rows]

    # Power-law log-log OLS fit of ln|kappa_xy/H| = alpha * ln(kappa_xx) + const
    # (alpha ~ 0 => intrinsic, alpha ~ 1 => side-jump, alpha ~ 2 => skew scattering!)
    def log_slope(subset: list[dict[str, Any]]) -> dict[str, float]:
        xs = [math.log(arb_to_float(x["_kxx"])) for x in subset]
        ys = [math.log(arb_to_float(x["_kxyH"])) for x in subset]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((a - mx) ** 2 for a in xs)
        sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        syy = sum((b - my) ** 2 for b in ys)
        slope = sxy / sxx
        r2 = (sxy * sxy) / (sxx * syy)
        return {"alpha_slope": slope, "r_squared": r2}

    fit_mott3 = log_slope(mott3)
    fit_all7 = log_slope(computed_rows)

    # =========================================================================
    # Part B: Exact p* = 0.23 pseudogap vertex jump lower bounds (arXiv:2003.00111)
    # =========================================================================
    kzz_021 = flint.arb("2.9")   # W/(K m), 20 K, 15 T (2007.05088 Table I)
    kzz_024 = flint.arb("1.2")   # W/(K m), 20 K, 15 T (2007.05088 Table I)
    kzy_021_20K = flint.arb("14.0")  # mW/(K m), 20 K, 15 T
    # 2003.00111 p. 13: at T = 10 K, |kappa_zy/T| < 0.01 mW/(K^2 m) at p=0.24 (~100x below p=0.21)
    # At T = 20 K, |kappa_zy| < 0.01 * 20 = 0.20 mW/(K m) at p=0.24
    kzy_024_20K_ub = flint.arb("0.01") * 20
    R_kzy_20K_lb = kzy_021_20K / kzy_024_20K_ub  # = 70x
    R_kzy_10K_lb = flint.arb("100")              # verbatim from 2003.00111 p. 13

    tau_ratio_024_021 = kzz_024 / kzz_021
    # kappa_zy ~ tau^m * Gamma_ch  =>  Gamma_ch(0.21)/Gamma_ch(0.24) = R_kzy * (tau_024/tau_021)^m
    jump_bounds = {
        "kzz_p021_WmK": arb_to_float(kzz_021),
        "kzz_p024_WmK": arb_to_float(kzz_024),
        "kzz_ratio_024_over_021": arb_to_float(tau_ratio_024_021),
        "at_20K_kzy_021_mWmK": arb_to_float(kzy_021_20K),
        "at_20K_kzy_024_ub_mWmK": arb_to_float(kzy_024_20K_ub),
        "at_20K_intrinsic_m0_lb": arb_to_float(R_kzy_20K_lb),
        "at_20K_sidejump_m1_lb": arb_to_float(R_kzy_20K_lb * tau_ratio_024_021),
        "at_20K_skew_m2_lb": arb_to_float(R_kzy_20K_lb * (tau_ratio_024_021 ** 2)),
        "at_10K_intrinsic_m0_lb": arb_to_float(R_kzy_10K_lb),
        "at_10K_sidejump_m1_lb_same_kzz_ratio": arb_to_float(R_kzy_10K_lb * tau_ratio_024_021),
        "at_10K_skew_m2_lb_same_kzz_ratio": arb_to_float(R_kzy_10K_lb * (tau_ratio_024_021 ** 2)),
        "sidejump_assumption_note": (
            "The side-jump jump bounds (>= 41.4x at 10 K, >= 29.0x at 20 K) assume the chiral-scatterer "
            "density n_ch is decoupled from the change in kappa_zz (i.e., a separate TR-symmetric rate "
            "dominates tau so kappa_zy^sj ~ tau^1 * n_ch * Delta_y_sj). If the same disorder controls both "
            "kappa_zz and kappa_zy^sj (tau^{-1} ~ n_ch), side-jump kappa_zy^sj is tau^0 and the required "
            "jump equals the m=0 bound (>= 100x at 10 K, >= 70x at 20 K)."
        ),
        "wf_check_note": "2003.00111 p. 13: rho_zz/rho_xx ~ 250 in Nd-LSCO p=0.24 => L_0 sigma_zy < 0.01 mW/(K^2 m).",
    }

    # =========================================================================
    # Part C: Exact 3D Yukawa & Layered-2D Fetter (1974) Thomas-Fermi Screening
    # in Metallic NCCO x = 0.16, 0.17 (arXiv:2310.15892v2)
    # =========================================================================
    # SymPy exact derivations:
    e_s, eps0_s, epsr_s, m_s, hbar_s, n_s = sp.symbols("e eps0 epsr m hbar n", positive=True)
    # 2D spin-degenerate free-electron DOS: g_2D = m / (pi hbar^2)
    g2d = m_s / (sp.pi * hbar_s**2)
    # 2D Thomas-Fermi wavevector: q_TF,2D = (e^2 / (2 eps0 epsr)) * g_2D = m e^2 / (2 pi eps0 epsr hbar^2) = 2 / a_B*
    qtf2d_sym = sp.simplify((e_s**2 / (2 * eps0_s * epsr_s)) * g2d)
    aB_star_sym = 4 * sp.pi * eps0_s * epsr_s * hbar_s**2 / (m_s * e_s**2)
    assert sp.simplify(qtf2d_sym - 2 / aB_star_sym) == 0

    # 3D spin-degenerate Thomas-Fermi wavevector: k_F = (3 pi^2 n)^{1/3}, g_3D = m k_F / (pi^2 hbar^2)
    # q_TF,3D^2 = (e^2 / (eps0 epsr)) * g_3D = (4 / pi) * k_F / a_B*
    kF_sym = (3 * sp.pi**2 * n_s) ** sp.Rational(1, 3)
    g3d = m_s * kF_sym / (sp.pi**2 * hbar_s**2)
    qtf3d_sq_sym = sp.simplify((e_s**2 / (eps0_s * epsr_s)) * g3d)
    assert sp.simplify(qtf3d_sq_sym - (4 / sp.pi) * kF_sym / aB_star_sym) == 0

    # 80-dps Arb evaluation for T'-NCCO (a = 3.94 A, c/2 = d = 6.04 A, x = 0.165)
    e_C = arb_const("e_C")
    kB = arb_const("kB_JK")
    eps0 = arb_const("eps0_Fm")
    m_e = arb_const("m_e_kg")
    hbar = arb_hbar()
    pi = arb_pi()

    a_lat = flint.arb("3.94e-10")   # m (T'-Nd2CuO4 in-plane lattice constant)
    d_lay = flint.arb("6.04e-10")   # m (interlayer CuO2 plane spacing c/2)
    x_dop = flint.arb("0.165")
    n_3d = x_dop / (a_lat * a_lat * d_lay)  # m^{-3}
    n_2d = x_dop / (a_lat * a_lat)          # m^{-2}
    v_s = flint.arb("3500")         # m/s acoustic phonon sound speed (also check 5200)

    kF_3d = (3 * pi * pi * n_3d) ** (flint.arb(1) / 3)
    kF_2d = (2 * pi * n_2d).sqrt()

    screening_sweep = []
    for eps_r in [5, 10, 15, 25]:
        for m_eff in [1, 2, 3, 4]:
            m_star = flint.arb(m_eff) * m_e
            aB_star = 4 * pi * eps0 * flint.arb(eps_r) * hbar * hbar / (m_star * e_C * e_C)
            qtf_2d = 2 / aB_star
            qtf_3d = (4 * kF_3d / (pi * aB_star)).sqrt()
            lam_tf_3d_A = (1 / qtf_3d) * flint.arb("1e10")
            lam_tf_2d_A = (1 / qtf_2d) * flint.arb("1e10")

            # At T = 22 K (NCCO peak), thermal acoustic q_th = k_B T / (hbar v_s)
            q_th_22 = kB * flint.arb("22") / (hbar * v_s)
            # 3D Yukawa |V_scr/V_bare|^2 = (q^2 / (q^2 + q_TF^2))^2
            atten_3d_22 = (q_th_22**2 / (q_th_22**2 + qtf_3d**2)) ** 2
            # Layered-2D Fetter (1974): eps(q, qz) = 1 + (q_TF,2D / q) * sinh(q d) / (cosh(q d) - cos(qz d))
            # Note: at qz*d = 0 (in-phase), sinh(qd)/(cosh(qd)-1) = coth(qd/2) ~ 2/(qd) -> q_TF,2D*2/(q^2 d) = q_TF,3D,eff^2/q^2!
            # At qz*d = pi (out-of-phase, worst case = weakest screening!), sinh(qd)/(cosh(qd)+1) = tanh(qd/2) ~ qd/2 -> 1 + q_TF,2D * d / 2!
            qd = q_th_22 * d_lay
            f_in = qd.sinh() / (qd.cosh() - 1)
            f_out = qd.sinh() / (qd.cosh() + 1)
            atten_fet_in = (1 / (1 + (qtf_2d / q_th_22) * f_in)) ** 2
            atten_fet_out = (1 / (1 + (qtf_2d / q_th_22) * f_out)) ** 2

            # Compare with zone-boundary q_BZ = pi / a (short-range core check!)
            q_bz = pi / a_lat
            atten_3d_bz = (q_bz**2 / (q_bz**2 + qtf_3d**2)) ** 2

            screening_sweep.append({
                "eps_r": eps_r,
                "m_eff": m_eff,
                "aB_star_A": arb_to_float(aB_star * flint.arb("1e10")),
                "qtf_2d_invA": arb_to_float(qtf_2d * flint.arb("1e-10")),
                "qtf_3d_invA": arb_to_float(qtf_3d * flint.arb("1e-10")),
                "lambda_tf_3d_A": arb_to_float(lam_tf_3d_A),
                "lambda_tf_2d_A": arb_to_float(lam_tf_2d_A),
                "q_th_22K_invA": arb_to_float(q_th_22 * flint.arb("1e-10")),
                "atten_V2_3D_Yukawa_22K": arb_to_float(atten_3d_22),
                "atten_V2_Fetter_qz0_22K": arb_to_float(atten_fet_in),
                "atten_V2_Fetter_qzpi_22K": arb_to_float(atten_fet_out),
                "atten_V2_3D_zone_boundary": arb_to_float(atten_3d_bz),
            })

    # Worst-case (weakest screening: eps_r = 25, m* = 1) vs typical (eps_r = 10, m* = 2)
    typ = [r for r in screening_sweep if r["eps_r"] == 10 and r["m_eff"] == 2][0]
    weak = [r for r in screening_sweep if r["eps_r"] == 25 and r["m_eff"] == 1][0]

    checks = {
        "printed_angles_2007_consistent": all(
            abs(r["angle_pct_exact"] - r["angle_pct_printed"]) < 0.025 for r in clean_rows
        ),
        "mott3_sidejump_spread_lt_1p5": stats_mott3["angle_over_H_sidejump"]["max_over_min"] < 1.5,
        "mott3_sidejump_beats_skew_cv": (
            stats_mott3["angle_over_H_sidejump"]["cv"] < stats_mott3["rhoH_over_H_skew"]["cv"]
        ),
        "mott3_sidejump_beats_intrinsic_cv": (
            stats_mott3["angle_over_H_sidejump"]["cv"] < stats_mott3["kxy_over_H_intrinsic"]["cv"]
        ),
        "all7_sidejump_beats_skew_and_intrinsic_cv": (
            stats_all7["angle_over_H_sidejump"]["cv"] < stats_all7["rhoH_over_H_skew"]["cv"]
            and stats_all7["angle_over_H_sidejump"]["cv"] < stats_all7["kxy_over_H_intrinsic"]["cv"]
        ),
        "mott3_log_slope_near_1": 0.85 < fit_mott3["alpha_slope"] < 1.35 and fit_mott3["r_squared"] > 0.97,
        "pstar_skew_lb_reduced_below_20x": jump_bounds["at_10K_skew_m2_lb_same_kzz_ratio"] < 20.0,
        "pstar_sidejump_lb_above_40x": jump_bounds["at_10K_sidejump_m1_lb_same_kzz_ratio"] > 40.0,
        "sympy_qtf2d_eq_2_over_aB": sp.simplify(qtf2d_sym - 2 / aB_star_sym) == 0,
        "sympy_qtf3d_sq_exact": sp.simplify(qtf3d_sq_sym - (4 / sp.pi) * kF_sym / aB_star_sym) == 0,
        "yukawa_3d_22K_suppressed_gt_500x_typ": typ["atten_V2_3D_Yukawa_22K"] < 2e-3,
        "yukawa_3d_22K_suppressed_gt_20x_weak": weak["atten_V2_3D_Yukawa_22K"] < 0.05,
        "fetter_qz0_suppressed_gt_1000x_typ": typ["atten_V2_Fetter_qz0_22K"] < 1e-3,
        "fetter_qzpi_loophole_exceeds_30pct_weak": weak["atten_V2_Fetter_qzpi_22K"] > 0.30,
    }
    all_passed = compute_all_passed(checks)
    assert all_passed, f"Theorem 5 checks failed: {[k for k, v in checks.items() if not v]}"

    payload = {
        "theorem": "T5_cross_compound_scaling_pstar_and_metallic_screening",
        "sources_arxiv": ["2007.05088v1", "2003.00111v2", "2310.15892v2"],
        "part_A_table1_2007_05088": {
            "rows": clean_rows,
            "stats_mott3_in_plane": stats_mott3,
            "stats_all7_cuprates": stats_all7,
            "log_log_ols_mott3": fit_mott3,
            "log_log_ols_all7": fit_all7,
            "sidejump_invariant_assumption_note": (
                "Treating |kappa_xy/(kappa_xx H)| as the side-jump tau^0 invariant assumes a chiral-scatterer "
                "density n_ch independent of the total phonon lifetime tau and the same across compounds "
                "(separate TR-symmetric scattering dominates kappa_xx ~ tau). If instead the same disorder "
                "sets both tau^{-1} ~ n_ch and side-jump kappa_xy^sj ~ n_ch * tau, then side-jump kappa_xy "
                "is lifetime-independent (tau^0) and falls into the |kappa_xy/H| class with the LARGEST "
                "cross-compound spread (Mott3: 9.53x, CV 0.893; all7: 16.1x, CV 1.249). Thus the small "
                "CV of |kappa_xy/(kappa_xx H)| discriminates only under the independent-n_ch assumption."
            ),
        },
        "part_B_pstar_023_bounds": jump_bounds,
        "part_C_metallic_ncco_screening": {
            "lattice_params": {
                "a_A": 3.94, "d_c_over_2_A": 6.04, "x_doping": 0.165,
                "n_3d_m3": arb_to_float(n_3d), "n_2d_m2": arb_to_float(n_2d),
                "kF_3d_invA": arb_to_float(kF_3d * flint.arb("1e-10")),
                "kF_2d_invA": arb_to_float(kF_2d * flint.arb("1e-10")),
                "v_s_ms": 3500.0,
            },
            "sympy_qtf2d": str(qtf2d_sym),
            "sympy_qtf3d_sq": str(qtf3d_sq_sym),
            "sweep": screening_sweep,
            "typical_eps10_m2": typ,
            "weakest_eps25_m1": weak,
        },
        "checks": checks,
        "all_passed": all_passed,
    }
    write_json(repo_root() / "data" / "results_t5.json", payload)
    print(f"[T5] PASS ({sum(checks.values())}/{len(checks)} checks); "
          f"Mott3 alpha={fit_mott3['alpha_slope']:.3f} (R2={fit_mott3['r_squared']:.4f}); "
          f"Mott3 CV: sj={stats_mott3['angle_over_H_sidejump']['cv']:.3f} vs "
          f"skew={stats_mott3['rhoH_over_H_skew']['cv']:.3f} vs intr={stats_mott3['kxy_over_H_intrinsic']['cv']:.3f}; "
          f"typ 3D atten={typ['atten_V2_3D_Yukawa_22K']:.2e}")


if __name__ == "__main__":
    main()
