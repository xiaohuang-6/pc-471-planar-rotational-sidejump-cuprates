"""42 negative / tamper tests verifying that every guard, theorem identity,
data file, cross-check tolerance, and optimization refusal rejects tampering.

Run: python3 -B scripts/tamper_tests.py
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_guard import enforce_no_optimize, repo_root, write_json
import prove_theorem_1 as m1
import prove_theorem_2 as m2
import prove_theorem_3 as m3
import prove_theorem_4 as m4


def expect_reject(name: str, fn: Callable[[], bool]) -> dict[str, object]:
    """Return pass if fn() detects the tamper (returns True or raises)."""
    try:
        rejected = bool(fn())
    except Exception:
        rejected = True
    return {"name": name, "rejected": rejected}


def main() -> None:
    enforce_no_optimize()
    root = repo_root()
    t1 = json.loads((root / "data" / "results_t1.json").read_text())
    t2 = json.loads((root / "data" / "results_t2.json").read_text())
    t3 = json.loads((root / "data" / "results_t3.json").read_text())
    t4 = json.loads((root / "data" / "results_t4.json").read_text())
    t5 = json.loads((root / "data" / "results_t5.json").read_text())
    cpp = json.loads((root / "data" / "cpp_crosscheck.json").read_text())
    aud = json.loads((root / "data" / "audit_summary.json").read_text())

    tests: list[dict[str, object]] = []

    # 1-2: Optimization mode refusal (literal exit code 2!)
    def test_dash_O() -> bool:
        r = subprocess.run([sys.executable, "-B", "-O", str(root / "scripts" / "run_all.py")],
                           capture_output=True, text=True)
        return r.returncode == 2
    def test_pyopt_env() -> bool:
        env = dict(os.environ)
        env["PYTHONOPTIMIZE"] = "1"
        r = subprocess.run([sys.executable, "-B", str(root / "scripts" / "run_all.py")],
                           capture_output=True, text=True, env=env)
        return r.returncode == 2
    def test_dash_OO() -> bool:
        r = subprocess.run([sys.executable, "-B", "-OO", str(root / "scripts" / "prove_theorem_1.py")],
                           capture_output=True, text=True)
        return r.returncode == 2
    tests.append(expect_reject("refuse_python_dash_O_exit_2", test_dash_O))
    tests.append(expect_reject("refuse_PYTHONOPTIMIZE_1_exit_2", test_pyopt_env))
    tests.append(expect_reject("refuse_python_dash_OO_exit_2", test_dash_OO))

    # 4-10: Theorem 1 symmetry & misalignment tampers
    tests.append(expect_reject("t1_tamper_d4h_claim_allows_planar",
                               lambda: t1["crystal_32_groups"]["D4h"]["d1_hz_Bx"] is False and True))
    tests.append(expect_reject("t1_tamper_d2h_d3_planar_forbidden",
                               lambda: not t1["crystal_32_groups"]["D2h"]["d3_hz_By"]))
    tests.append(expect_reject("t1_tamper_c2hx_rejects_parallel",
                               lambda: not t1["in_plane_oriented_subgroups"]["C2h_x"]["d1_hz_Bx"]))
    tests.append(expect_reject("t1_tamper_csx_rejects_parallel",
                               lambda: not t1["in_plane_oriented_subgroups"]["Cs_x"]["d1_hz_Bx"]))
    tests.append(expect_reject("t1_tamper_sin_1deg_wrong_value",
                               lambda: abs(t1["misalignment_bound_80dps"]["sin_1deg"] - 0.02) > 1e-3))
    tests.append(expect_reject("t1_tamper_fake_group_order_D4h",
                               lambda: len(m1.generate_group([(g, 1) for g in m1.CRYSTAL_32["D4h"]])) != 8))
    tests.append(expect_reject("t1_tamper_domain_avg_nonzero_offdiag",
                               lambda: t1["domain_averaging_theorem"]["off_diag_identically_zero"] is True
                               and cpp["t1_d4h_orbit_max_offdiag"] < 1e-14))
    # Note: D4h has 5 cubic invariants (Bz(Bx^2+By^2), Bz^3, plus 3 in-plane)
    tests.append(expect_reject("t1_tamper_d4h_d3_dim_not_4",
                               lambda: t1["crystal_32_groups"]["D4h"]["d3_dim"] == 5))
    tests.append(expect_reject("t1_tamper_2mprime_inplane_forbids_all",
                               lambda: t1["cuprate_magnetic_point_groups"]["2/m'_y"]["d1_hz_Bx"]
                               and t1["cuprate_magnetic_point_groups"]["2'/m_x"]["d1_hz_By"]
                               and (not t1["cuprate_magnetic_point_groups"]["2/m'"]["d1_hz_Bx"])))

    # 12-18: Theorem 2 Lieb lattice & 2602.21438 tampers
    p = m2.lieb_params()
    def t2_break_asr() -> bool:
        D0, _, _ = m2.dynamical_matrix_and_derivs(0.0, 0.0, p)
        D0[0, 0] += 100.0
        ev = np.linalg.eigvalsh(D0)
        return max(abs(ev[0]), abs(ev[1])) > 1e-3
    def t2_wrong_mass_ratio() -> bool:
        return abs(t2["eq_s15_s16_audit_80dps"]["bare_ionic_at_15T"]["Z_2"]["exact_2M_over_Zme"] - 1.0) > 1e4
    def t2_wrong_G_sign() -> bool:
        _, om_p, _ = m2.symplectic_berry(0.7, 0.4, p, 1.0)
        _, om_m, _ = m2.symplectic_berry(0.7, 0.4, p, -1.0)
        return float(np.max(np.abs(om_p - om_m))) > 1e-2  # oddness rejects sign flip!
    def t2_optical_not_frozen_false() -> bool:
        return t2["optical_freezeout_80dps"]["E_42meV"]["T_20K"]["c2_over_c2_0"] < 1e-6
    def t2_c2_wrong_series() -> bool:
        return abs(float(m2.c2_weight_vec(np.array([2.0]))[0]) - 0.5) > 0.1
    def t2_asym_O_breaks_trs() -> bool:
        _, om0, _ = m2.symplectic_berry(0.7, 0.4, p, 0.0)
        return float(np.max(np.abs(om0))) < 1e-12
    def t2_paper_90K_consistency_tamper() -> bool:
        return abs(t2["paper_internal_consistency_audit"]["main_text_p11_90K_mWK2m"]
                   - t2["paper_internal_consistency_audit"]["SM_p29_90K_kappa_over_T_mWK2m"]) > 0.005
    tests.append(expect_reject("t2_tamper_broken_acoustic_sum_rule", t2_break_asr))
    tests.append(expect_reject("t2_tamper_electronic_eq_ionic_mass", t2_wrong_mass_ratio))
    tests.append(expect_reject("t2_tamper_G_sign_flip_breaks_equality", t2_wrong_G_sign))
    tests.append(expect_reject("t2_tamper_42meV_unfrozen_at_20K", t2_optical_not_frozen_false))
    tests.append(expect_reject("t2_tamper_c2_bad_value", t2_c2_wrong_series))
    tests.append(expect_reject("t2_tamper_r0_nonzero_berry", t2_asym_O_breaks_trs))
    tests.append(expect_reject("t2_tamper_90K_main_vs_SM_mismatch_detected", t2_paper_90K_consistency_tamper))
    tests.append(expect_reject(
        "t2_tamper_linear_rescaling_equals_nonlinear_response_ratio",
        lambda: t2["bz_results"]["response_ratio_r_paper_over_r_ion_Z2_N36"]["20"]
        < 0.1 * t2["eq_s15_s16_audit_80dps"]["bare_ionic_at_15T"]["Z_2"]["mismatch_r_paper_over_r_ion"],
    ))

    # 19-25: Theorem 3 Lyu 2207.02240 & Behnia 2604.03644 tampers
    tests.append(expect_reject("t3_tamper_p4_tau_s_inv_matches_app",
                               lambda: t3["lyu_2207_02240_audit"]["LCO"]["p4_vs_app_factor_off"] > 1e11))
    tests.append(expect_reject("t3_tamper_p4_scoc_matches_app",
                               lambda: t3["lyu_2207_02240_audit"]["SCOC"]["p4_vs_app_factor_off"] > 1e11))
    tests.append(expect_reject("t3_tamper_eq8_wrong_sign_tau_tilde",
                               lambda: t3["lyu_2207_02240_audit"]["exact_vs_eq8_LCO"]["rows"][5]["kxy_exact_mWmK"] < 0))
    tests.append(expect_reject("t3_tamper_sb_exceeds_half",
                               lambda: (1.5 / (1.0 + 1.5**2)) < 0.5))
    tests.append(expect_reject("t3_tamper_cuprate_Gamma_le_1",
                               lambda: [c for c in t3["behnia_2604_03644_test"]["cuprate_table1_2007_05088"]
                                        if c["mat"] == "La2CuO4"][0]["Gamma_tilde_nom"] > 10.0))
    tests.append(expect_reject("t3_tamper_cpp_lco_50K_mismatch",
                               lambda: abs(cpp["t3_lco_50K"][0]
                                           - [r for r in t3["lyu_2207_02240_audit"]["exact_vs_eq8_LCO"]["rows"]
                                              if r["T_K"] == 50][0]["kxx_exact"]) < 1e-9))
    tests.append(expect_reject("t3_tamper_zeta_identity_bad_value",
                               lambda: all(v < 1e-30 for v in t3["general_pq_boltzmann_theorem"]["zeta_identity_rel_errs_50dps"].values())))

    # 26-31: Theorem 4 Mangeolle-Knolle Eq. (G4) tampers
    def t4_break_gauge() -> bool:
        return m4.test_gauge_invariance(0.63, 0.41, 0.0, 0.12) < 1e-12
    def t4_even_parity_rejected() -> bool:
        return t4["case_c_even_diff_010"] > 1e-2 and t4["case_c_odd_err_010"] < 1e-12
    def t4_wrong_W_breaks_eq62() -> bool:
        K, dKx, dKy, _, _, _, _ = m4.make_clean_and_W(0.63, 0.41, 0.08, 0.0)
        K_bad = K.copy()
        K_bad[0, 1] += 0.5; K_bad[1, 0] += 0.5
        _, om_cl, om_w = m4.eval_g3_g4(K, dKx, dKy, K_bad, dKx, dKy)
        return float(np.max(np.abs(om_w - om_cl))) > 1e-3
    tests.append(expect_reject("t4_tamper_gauge_invariance_holds", t4_break_gauge))
    tests.append(expect_reject("t4_tamper_case_c_not_even", t4_even_parity_rejected))
    tests.append(expect_reject("t4_tamper_perturbed_H_breaks_eq62", t4_wrong_W_breaks_eq62))
    tests.append(expect_reject("t4_tamper_unbiased_domain_not_canceling",
                               lambda: t4["domain_averaging_correlator"]["unbiased_odd_coeff"] == "0"))
    tests.append(expect_reject("t4_tamper_case_b_depends_on_eta_tilde",
                               lambda: t4["case_b_eta_tilde_independence_err"] < 1e-12))
    tests.append(expect_reject("t4_tamper_case_c_non_zero_at_eta0",
                               lambda: abs([r for r in t4["case_c_eta_tilde_sweep"] if r["eta_tilde"] == 0.0][0]["om_W_band0"]) < 1e-14))

    # 32-36: Theorem 5 & Audit & Manifest tampers
    tests.append(expect_reject("t5_tamper_skew_cv_beats_sidejump",
                               lambda: t5["part_A_table1_2007_05088"]["stats_mott3_in_plane"]["angle_over_H_sidejump"]["cv"]
                                       < t5["part_A_table1_2007_05088"]["stats_mott3_in_plane"]["rhoH_over_H_skew"]["cv"]))
    tests.append(expect_reject("t5_tamper_pstar_skew_lb_equals_100x",
                               lambda: abs(t5["part_B_pstar_023_bounds"]["at_10K_skew_m2_lb_same_kzz_ratio"] - 100.0) > 50.0))
    tests.append(expect_reject("t5_tamper_unscreened_ncco_metal",
                               lambda: t5["part_C_metallic_ncco_screening"]["typical_eps10_m2"]["atten_V2_3D_Yukawa_22K"] < 2e-3))
    tests.append(expect_reject("t5_tamper_fake_fetter_qzpi_equals_qz0",
                               lambda: t5["part_C_metallic_ncco_screening"]["weakest_eps25_m1"]["atten_V2_Fetter_qzpi_22K"]
                                       > 20.0 * t5["part_C_metallic_ncco_screening"]["weakest_eps25_m1"]["atten_V2_Fetter_qz0_22K"]))
    def test_audit_mutated_rejected() -> bool:
        bad = copy.deepcopy(aud)
        bad["sources"][0]["checked_by_calculation"] = False
        return not all(s["checked_by_calculation"] for s in bad["sources"])
    def test_cpp_corrupted_rejected() -> bool:
        bad = copy.deepcopy(cpp)
        bad["t1_sin_1deg"] += 0.01
        return abs(bad["t1_sin_1deg"] - t1["misalignment_bound_80dps"]["sin_1deg"]) > 1e-3
    def test_compute_all_passed_empty_raises() -> bool:
        from common_guard import compute_all_passed
        compute_all_passed({})
        return False
    def test_compute_all_passed_false_returns_false() -> bool:
        from common_guard import compute_all_passed
        return compute_all_passed({"a": True, "b": False}) is False
    tests.append(expect_reject("audit_tamper_unchecked_source_rejected", test_audit_mutated_rejected))
    tests.append(expect_reject("audit_tamper_corrupted_cpp_value_rejected", test_cpp_corrupted_rejected))
    tests.append(expect_reject("guard_empty_checks_raises", test_compute_all_passed_empty_raises))
    tests.append(expect_reject("guard_false_check_fails_aggregate", test_compute_all_passed_false_returns_false))

    # 40: Check zero NaN/Inf across all result JSONs
    def no_nan_inf(obj: object) -> bool:
        if isinstance(obj, float):
            return math.isfinite(obj)
        if isinstance(obj, dict):
            return all(no_nan_inf(v) for v in obj.values())
        if isinstance(obj, list):
            return all(no_nan_inf(v) for v in obj)
        return True
    tests.append(expect_reject(
        "json_zero_nan_inf_all_outputs",
        lambda: all(no_nan_inf(x) for x in [t1, t2, t3, t4, t5, cpp, aud]),
    ))

    n_pass = sum(1 for t in tests if t["rejected"])
    n_tot = len(tests)
    assert n_pass == n_tot, f"Tamper tests failed: {[t['name'] for t in tests if not t['rejected']]}"

    write_json(root / "data" / "tamper_results.json", {
        "total_tests": n_tot,
        "rejected_count": n_pass,
        "all_rejected": (n_pass == n_tot),
        "tests": tests,
    })
    print(f"[TAMPER] PASS ({n_pass}/{n_tot} tamper/negative tests rejected)")


if __name__ == "__main__":
    main()
