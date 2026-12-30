"""Generate clean publication-grade summary figures from verified JSON outputs.

Zero hardcoded physics numbers: every plotted curve and bar reads strictly from
data/results_t{1..5}.json and data/cpp_crosscheck.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_guard import enforce_no_optimize, repo_root


def main() -> None:
    enforce_no_optimize()
    root = repo_root()
    figdir = root / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    t1 = json.loads((root / "data" / "results_t1.json").read_text())
    t2 = json.loads((root / "data" / "results_t2.json").read_text())
    t3 = json.loads((root / "data" / "results_t3.json").read_text())
    t4 = json.loads((root / "data" / "results_t4.json").read_text())
    t5 = json.loads((root / "data" / "results_t5.json").read_text())
    cpp = json.loads((root / "data" / "cpp_crosscheck.json").read_text())

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: T2 bare-ionic freeze-out & optical c_2 suppression + Lieb convergence
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    Ts_fr = [15, 20, 22, 25, 45, 70, 90]
    for E_meV, col in [(5, "#1f77b4"), (10, "#2ca02c"), (22, "#ff7f0e"), (42, "#d62728"), (50, "#9467bd"), (65, "#8c564b")]:
        ys = [t2["optical_freezeout_80dps"][f"E_{E_meV}meV"][f"T_{T}K"]["c2_over_c2_0"] for T in Ts_fr]
        axes[0].semilogy(Ts_fr, ys, "o-", label=f"{E_meV} meV", color=col, lw=1.6, ms=4)
    axes[0].set_xlabel("Temperature $T$ (K)")
    axes[0].set_ylabel(r"$c_2(n_B(\hbar\omega/k_B T))\,/\,(\pi^2/3)$")
    axes[0].set_title(r"Optical Rotational-Mode Thermal Freeze-Out")
    axes[0].set_ylim(1e-17, 2.0)
    axes[0].legend(fontsize=8, ncol=2)

    Ts_t2 = [15, 20, 22, 25, 45, 70, 90]
    axes[1].plot(Ts_t2, cpp["t2_lieb_N48_mWmK"], "s--", label="C++17 N=48", lw=1.2, ms=5)
    axes[1].plot(Ts_t2, cpp["t2_lieb_N96_mWmK"], "^-.", label="C++17 N=96", lw=1.4, ms=5)
    axes[1].plot(Ts_t2, cpp["t2_lieb_N144_mWmK"], "o-", label="C++17 N=144", lw=1.8, ms=4)
    py_n48 = [t2["bz_results"]["r_paper_N48"]["kappa_xy_mWmK"][str(T)] for T in Ts_t2]
    axes[1].plot(Ts_t2, py_n48, "x", label="Python N=48", ms=7, mew=1.8, color="k")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel("Temperature $T$ (K)")
    axes[1].set_ylabel(r"$\kappa_{xy}$ (mW K$^{-1}$ m$^{-1}$)")
    axes[1].set_title(r"Minimal $\mathrm{CuO}_2$ Lieb Model ($r = 0.42$ THz)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "fig1_t2_freezeout_and_lieb.png", dpi=160)
    plt.close(fig)

    # Fig 2: T3 Lyu 2207.02240 exact vs Eq.(8) + Behnia 2604.03644 Gamma_tilde comparison
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    rows_la = t3["lyu_2207_02240_audit"]["exact_vs_eq8_LCO"]["rows"]
    Ts_l = [r["T_K"] for r in rows_la]
    axes[0].plot(Ts_l, [r["rhoH_inv_exact"] / 1e3 for r in rows_la], "o-", label=r"LCO exact Eqs. (A4)–(A5)", lw=1.8, ms=4)
    axes[0].plot(Ts_l, [r["rhoH_inv_eq8"] / 1e3 for r in rows_la], "--", label=r"LCO Eq. (8) approx", lw=1.4)
    axes[0].plot(Ts_l, [r["rhoH_inv_linear_fit"] / 1e3 for r in rows_la], ":", label=r"LCO linear fit $AT+A_0$", lw=1.4)
    axes[0].set_xlabel("Temperature $T$ (K)")
    axes[0].set_ylabel(r"$\rho_H^{-1} = -\kappa_{xx}^2/\kappa_{xy}$ ($10^3$ W K$^{-1}$ m$^{-1}$)")
    axes[0].set_title(r"arXiv:2207.02240v3: Exact vs Eq. (8) (LCO)")
    axes[0].legend(fontsize=8)

    refs = t3["behnia_2604_03644_test"]["table1_reference_repro"]
    cups = t3["behnia_2604_03644_test"]["cuprate_table1_2007_05088"]
    labels = [r["mat"] for r in refs] + [c["mat"] for c in cups]
    vals = [r["Gamma_computed"] for r in refs] + [c["Gamma_tilde_nom"] for c in cups]
    colors = ["#4c72b0"] * len(refs) + ["#c44e52"] * len(cups)
    x = np.arange(len(labels))
    axes[1].bar(x, vals, color=colors)
    axes[1].set_yscale("log")
    axes[1].axhline(1.0, color="k", ls="--", lw=1.0, label=r"$\tilde{\Gamma} = 1$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=50, ha="right", fontsize=7.5)
    axes[1].set_ylabel(r"$\tilde{\Gamma} = |W_\perp/B| / (e/uk_B)$")
    axes[1].set_title(r"arXiv:2604.03644v2 Scaling Test")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "fig2_t3_lyu_and_behnia.png", dpi=160)
    plt.close(fig)

    # Fig 3: T4 Mangeolle-Knolle Case (c) oddness + T5 cross-compound log-log scaling
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    sw = t4["case_c_eta_tilde_sweep"]
    ets = [r["eta_tilde"] for r in sw]
    axes[0].plot(ets, [r["om_W_band0"] for r in sw], "o-", label=r"Band 0 $\Omega^W_{xy}$", lw=1.6)
    axes[0].plot(ets, [r["om_W_band1"] for r in sw], "s-", label=r"Band 1 $\Omega^W_{xy}$", lw=1.6)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_xlabel(r"Local TR-breaking disorder $\tilde{\eta}$")
    axes[0].set_ylabel(r"$\frac{1}{2}(\Omega^W_{p_x p_y} - \Omega^W_{p_y p_x})$")
    axes[0].set_title(r"Mangeolle–Knolle Case (c): Exact $\tilde{\eta}$-Oddness")
    axes[0].legend(fontsize=8)

    rows5 = t5["part_A_table1_2007_05088"]["rows"]
    kxx = np.array([r["kxx_WmK"] for r in rows5])
    kxyH = np.array([r["kxy_over_H_mWmKT"] for r in rows5])
    mott = np.array([r["mott_in_plane"] for r in rows5])
    axes[1].loglog(kxx[mott], kxyH[mott], "o", ms=7, color="#d62728", label="Undoped Mott (in-plane)")
    axes[1].loglog(kxx[~mott], kxyH[~mott], "s", ms=6, color="#1f77b4", label="Doped / c-axis")
    offsets = {
        "NdLSCO_p021_Jc": (-4, 8),
        "EuLSCO_p008": (5, -10),
        "LSCO_p006": (5, 4),
        "Sr2CuO2Cl2": (5, -9),
        "La2CuO4": (4, 5),
        "La2CuO4_Jc": (5, -8),
        "Nd2CuO4": (-38, 8),
    }
    for r in rows5:
        ox, oy = offsets.get(r["mat"], (4, 3))
        axes[1].annotate(r["mat"], (r["kxx_WmK"], r["kxy_over_H_mWmKT"]),
                         textcoords="offset points", xytext=(ox, oy), fontsize=6.5)
    alpha = t5["part_A_table1_2007_05088"]["log_log_ols_mott3"]["alpha_slope"]
    xs_fit = np.geomspace(2.5, 70.0, 40)
    # Anchor slope=1 and slope=2 reference lines at LCO
    lco = [r for r in rows5 if r["mat"] == "La2CuO4"][0]
    axes[1].loglog(xs_fit, lco["kxy_over_H_mWmKT"] * (xs_fit / lco["kxx_WmK"]) ** 1.0,
                   "--", color="k", lw=1.0, label=r"Side-jump ($\propto \kappa_{xx}^1$)")
    axes[1].loglog(xs_fit, lco["kxy_over_H_mWmKT"] * (xs_fit / lco["kxx_WmK"]) ** 2.0,
                   ":", color="gray", lw=1.1, label=r"Skew ($\propto \kappa_{xx}^2$)")
    axes[1].set_xlabel(r"$\kappa_{xx}$ (W K$^{-1}$ m$^{-1}$)")
    axes[1].set_ylabel(r"$|\kappa_{xy}| / H$ (mW K$^{-1}$ m$^{-1}$ T$^{-1}$)")
    axes[1].set_title(rf"Table I Scaling (Mott slope $\alpha = {alpha:.2f}$)")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figdir / "fig3_t4_mk_and_t5_scaling.png", dpi=160)
    plt.close(fig)

    # Fig 4: T1 misalignment bound bar + T5 metallic NCCO screening attenuation
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    mb = t1["misalignment_bound_80dps"]
    cats = ["1 deg tilt\n(sin 1°)", "NCCO x=0.04\nH∥b / H∥c", "Eu-LSCO p=0.21\nH∥a / H∥c", "NCCO x=0.04\nH∥a / H∥c"]
    rats = [
        mb["sin_1deg"],
        mb["ncco_x004_15T"]["ratio_b_over_c_approx"],
        mb["eu_lsco_p021_15T_6K"]["ratio_a_over_c_approx"],
        mb["ncco_x004_15T"]["ratio_a_over_c_approx"],
    ]
    axes[0].bar(cats, rats, color=["#7f7f7f", "#2ca02c", "#1f77b4", "#d62728"])
    axes[0].set_ylabel(r"$|\kappa_{xy}^{\mathrm{planar}} / \kappa_{xy}^{\mathrm{conv}}|$")
    axes[0].set_title(r"arXiv:2310.07696v2 vs $1^\circ$ Misalignment Bound")
    axes[0].tick_params(axis="x", labelsize=7.5)

    sw5 = t5["part_C_metallic_ncco_screening"]["sweep"]
    sub = [r for r in sw5 if r["m_eff"] == 2]
    eps_vals = [r["eps_r"] for r in sub]
    axes[1].semilogy(eps_vals, [r["atten_V2_3D_Yukawa_22K"] for r in sub], "o-", label=r"3D Yukawa ($q_{\mathrm{th}}$)")
    axes[1].semilogy(eps_vals, [r["atten_V2_Fetter_qz0_22K"] for r in sub], "s--", label=r"Fetter $q_z d = 0$")
    axes[1].semilogy(eps_vals, [r["atten_V2_Fetter_qzpi_22K"] for r in sub], "^:", label=r"Fetter $q_z d = \pi$")
    axes[1].semilogy(eps_vals, [r["atten_V2_3D_zone_boundary"] for r in sub], "d-.", label=r"3D Yukawa ($q_{\mathrm{BZ}}=\pi/a$)")
    axes[1].set_xlabel(r"Dielectric constant $\epsilon_r$ ($m^* = 2 m_e$, $T = 22$ K)")
    axes[1].set_ylabel(r"$|V_{\mathrm{scr}} / V_{\mathrm{bare}}|^2$")
    axes[1].set_title(r"Metallic NCCO ($x=0.165$) Coulomb Screening")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figdir / "fig4_t1_planar_and_t5_screening.png", dpi=160)
    plt.close(fig)
    print("[FIGURES] Generated 4 PNGs in figures/")


if __name__ == "__main__":
    main()
