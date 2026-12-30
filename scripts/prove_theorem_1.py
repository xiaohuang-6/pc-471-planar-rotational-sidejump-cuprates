"""Theorem 1: Exact Onsager-Casimir Magnetic Point-Group Selection Rules and
Minimum-Symmetry-Breaking Bounds for the Planar Phonon Thermal Hall Effect
in Cuprates (arXiv:2310.07696, PRX 14, 011011 (2024)).

Method:
1. Represent the B-odd antisymmetric thermal conductivity tensor by its axial
   Hall vector h_k(B) = (1/2) eps_{kij} kappa_{ij}^{odd}(B), so
   kappa_{ij}^{odd}(B) = eps_{ijk} h_k(B) with h_k(-B) = -h_k(B).
2. Under a unitary point-group element R in O(3), h transforms as an axial
   vector: det(R) R h(R^{-1} B) = h(B). Under an antiunitary magnetic symmetry
   T * R, time reversal flips both h -> -h and B -> -B; thus
   -det(R) R h(-R^{-1} B) = h(B).
   For any odd-degree homogeneous polynomial map h(B) of degree d (odd),
   h(-R^{-1} B) = -h(R^{-1} B), so the two minus signs cancel identically!
   Wait: check spontaneous (d = 0) term separately: for d = 0, T * R imposes
   -det(R) R h(0) = h(0), allowing weak ferromagnetism (e.g., LCO m'm'm)!
3. Build exact Reynolds-operator projectors in SymPy (rational arithmetic,
   zero floating-point error) for:
   - All 32 crystallographic grey point groups (d = 1 and d = 3, plus d = 5
     check for D_4h and D_2h)
   - Cuprate AFM magnetic point groups (m'm'm, mmm', m'mm, mm'm, 4'/m'm'm,
     4/m'm'm', 4'/mmm', 2'/m', 2/m', 2'/m, m', 2')
   - Domain-orbit averaging over D_4h for lowered local symmetry groups
     (C_2h, C_2, C_s, C_i, C_1).
4. Compute exact 80-dps Arb experimental field-misalignment bound sin(1 deg)
   and compare against visually inspected plots from arXiv:2310.07696.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import flint
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_guard import (
    arb_pi,
    arb_to_float,
    compute_all_passed,
    enforce_no_optimize,
    repo_root,
    write_json,
)


# Exact rational/radical 3x3 generators in O(3)
I3 = sp.eye(3)
INV = -sp.eye(3)
C2Z = sp.diag(-1, -1, 1)
C2X = sp.diag(1, -1, -1)
C2Y = sp.diag(-1, 1, -1)
C2D = sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, -1]])     # along [110]
C2DP = sp.Matrix([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])  # along [1-10]
C4Z = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
S4Z = sp.Matrix([[0, 1, 0], [-1, 0, 0], [0, 0, -1]])    # I * C4Z^{-1}
SIGZ = sp.diag(1, 1, -1)
SIGX = sp.diag(-1, 1, 1)
SIGY = sp.diag(1, -1, 1)
SIGD = sp.Matrix([[0, -1, 0], [-1, 0, 0], [0, 0, 1]])   # mirror perp [110]
C3Z = sp.Matrix([
    [-sp.Rational(1, 2), -sp.sqrt(3) / 2, 0],
    [sp.sqrt(3) / 2, -sp.Rational(1, 2), 0],
    [0, 0, 1],
])
C6Z = sp.Matrix([
    [sp.Rational(1, 2), -sp.sqrt(3) / 2, 0],
    [sp.sqrt(3) / 2, sp.Rational(1, 2), 0],
    [0, 0, 1],
])
C3_111 = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
C4X = sp.Matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
C2_110 = C2D
SIGX_C3_DIAG = sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 1]])  # mirror swaps x<->y


def _mat_key(m: sp.Matrix) -> tuple[str, ...]:
    return tuple(str(sp.simplify(x)) for x in m)


def generate_group(gens: list[tuple[sp.Matrix, int]]) -> list[tuple[sp.Matrix, int]]:
    """Generate finite magnetic point group of pairs (R, t) where t=+1 unitary,
    t=-1 antiunitary (T * R).
    """
    seen: dict[tuple[tuple[str, ...], int], tuple[sp.Matrix, int]] = {}
    queue: list[tuple[sp.Matrix, int]] = [(I3, 1)]
    seen[(_mat_key(I3), 1)] = (I3, 1)
    while queue:
        a, ta = queue.pop(0)
        for b, tb in gens:
            prod = sp.simplify(a * b)
            tp = ta * tb
            k = (_mat_key(prod), tp)
            if k not in seen:
                seen[k] = (prod, tp)
                queue.append((prod, tp))
                if len(seen) > 128:
                    raise RuntimeError("Group closure exceeded 128 elements")
    return list(seen.values())


# All 32 crystallographic point groups (Schoenflies -> unitary generators)
CRYSTAL_32: dict[str, list[sp.Matrix]] = {
    "C1":  [],
    "Ci":  [INV],
    "C2":  [C2Z],
    "Cs":  [SIGZ],
    "C2h": [C2Z, SIGZ],
    "D2":  [C2Z, C2X],
    "C2v": [C2Z, SIGX],
    "D2h": [C2Z, C2X, INV],
    "C4":  [C4Z],
    "S4":  [S4Z],
    "C4h": [C4Z, INV],
    "D4":  [C4Z, C2X],
    "C4v": [C4Z, SIGX],
    "D2d": [S4Z, C2X],
    "D4h": [C4Z, C2X, INV],
    "C3":  [C3Z],
    "S6":  [C3Z, INV],
    "D3":  [C3Z, C2X],
    "C3v": [C3Z, SIGY],
    "D3d": [C3Z, C2X, INV],
    "C6":  [C6Z],
    "C3h": [C6Z * C2Z * SIGZ],  # S3 = C3 * sig_z
    "C6h": [C6Z, INV],
    "D6":  [C6Z, C2X],
    "C6v": [C6Z, SIGX],
    "D3h": [C3Z, SIGZ, SIGY],
    "D6h": [C6Z, C2X, INV],
    "T":   [C3_111, C2Z, C2X],
    "Th":  [C3_111, C2Z, C2X, INV],
    "O":   [C3_111, C4Z, C4X],
    "Td":  [C3_111, S4Z, SIGX_C3_DIAG],
    "Oh":  [C3_111, C4Z, C4X, INV],
}
# Correct C3h generator explicitly: C3Z * SIGZ = S3
CRYSTAL_32["C3h"] = [C3Z, SIGZ]

EXPECTED_ORDERS_32: dict[str, int] = {
    "C1": 1, "Ci": 2, "C2": 2, "Cs": 2, "C2h": 4,
    "D2": 4, "C2v": 4, "D2h": 8,
    "C4": 4, "S4": 4, "C4h": 8, "D4": 8, "C4v": 8, "D2d": 8, "D4h": 16,
    "C3": 3, "S6": 6, "D3": 6, "C3v": 6, "D3d": 12,
    "C6": 6, "C3h": 6, "C6h": 12, "D6": 12, "C6v": 12, "D3h": 12, "D6h": 24,
    "T": 12, "Th": 24, "O": 24, "Td": 24, "Oh": 48,
}

# Orientations with planar axis in-plane (critical for x-parallel current!)
IN_PLANE_GROUPS: dict[str, list[sp.Matrix]] = {
    "C2_x":   [C2X],
    "C2_y":   [C2Y],
    "C2_110": [C2D],
    "Cs_x":   [SIGX],   # mirror perp x (contains y, z)
    "Cs_y":   [SIGY],   # mirror perp y (contains x, z)
    "Cs_110": [SIGD],   # mirror perp [110]
    "C2h_x":  [C2X, INV],
    "C2h_y":  [C2Y, INV],
    "C2h_z":  [C2Z, INV],
    "C2h_110": [C2D, INV],
    "C2v_z":  [C2Z, SIGX],
    "C2v_x":  [C2X, SIGZ],
    "C2v_y":  [C2Y, SIGZ],
    "D2h":    [C2Z, C2X, INV],
    "D4h":    [C4Z, C2X, INV],
}

# Key cuprate magnetic point groups (generators with t=+1 unitary, t=-1 antiunitary).
# Orientations are given EXPLICITLY because monoclinic subgroups allow linear
# planar Hall response whenever their unique twofold axis or mirror normal lies
# in the ab plane (e.g. // a, // b, or // [110]), and forbid it when // c!
MAG_GROUPS: dict[str, tuple[str, list[tuple[sp.Matrix, int]]]] = {
    "4/mmm1'":  ("Paramagnetic tetragonal (NCCO, Eu-LSCO, SCOC T>T_N; c-axis unique)",
                 [(C4Z, 1), (C2X, 1), (INV, 1), (I3, -1)]),
    "mmm1'":    ("Paramagnetic orthorhombic (LCO T>T_N, YBCO; axes // a,b,c)",
                 [(C2Z, 1), (C2X, 1), (INV, 1), (I3, -1)]),
    "m'm'm":    ("Orthorhombic canted AFM allowing weak FM M_c (e.g. LCO single layer)",
                 [(SIGX, -1), (SIGY, -1), (SIGZ, 1)]),
    "m'mm":     ("Collinear AFM, spins along a (h_x(0) allowed)",
                 [(SIGX, -1), (SIGY, 1), (SIGZ, 1)]),
    "mm'm":     ("Collinear AFM, spins along b (h_y(0) allowed)",
                 [(SIGX, 1), (SIGY, -1), (SIGZ, 1)]),
    "mmm'":     ("Collinear AFM, spins along c (h_z(0) allowed)",
                 [(SIGX, 1), (SIGY, 1), (SIGZ, -1)]),
    "4'/m'm'm": ("Tetragonal noncollinear/altermagnetic candidate (no M(0))",
                 [(C4Z, -1), (C2X, -1), (INV, 1)]),
    "4/m'm'm'": ("Tetragonal magnetoelectric (P,T-broken, PT-preserved)",
                 [(C4Z, 1), (C2X, 1), (INV, -1)]),
    "4'/mmm'":  ("Tetragonal type-III AFM with C4' and sig_z'",
                 [(C4Z, -1), (C2X, 1), (SIGZ, -1)]),
    "4/mm'm'":  ("Tetragonal FM M_c (h_z(0) allowed)",
                 [(C4Z, 1), (C2X, -1), (INV, 1)]),
    "2'/m'":    ("Monoclinic (C2' || a, sig_a') — planar M_b/M_c allowed",
                 [(C2X, -1), (SIGX, -1)]),
    "2'/m'_y":  ("Monoclinic (C2' || b, sig_b') — planar M_a/M_c allowed",
                 [(C2Y, -1), (SIGY, -1)]),
    "2'/m'_z":  ("Monoclinic (C2' || c, sig_c') — forbids planar B-odd",
                 [(C2Z, -1), (SIGZ, -1)]),
    "2/m'":     ("Monoclinic ME (C2 || c, INV') — PT-symmetric, forbids planar B-odd",
                 [(C2Z, 1), (INV, -1)]),
    "2/m'_x":   ("Monoclinic ME (C2 || a, INV') — PT-symmetric, allows H // b",
                 [(C2X, 1), (INV, -1)]),
    "2/m'_y":   ("Monoclinic ME (C2 || b, INV') — PT-symmetric, allows H // a",
                 [(C2Y, 1), (INV, -1)]),
    "2/m'_110": ("Monoclinic ME (C2 || [110], INV') — allows both, chi_zx = -chi_zy",
                 [(C2D, 1), (INV, -1)]),
    "2'/m":     ("Monoclinic canted (C2' || c, sig_c) — forbids planar B-odd",
                 [(C2Z, -1), (SIGZ, 1)]),
    "2'/m_x":   ("Monoclinic canted (C2' || a, sig_a) — allows H // b",
                 [(C2X, -1), (SIGX, 1)]),
    "2'/m_y":   ("Monoclinic canted (C2' || b, sig_b) — allows H // a",
                 [(C2Y, -1), (SIGY, 1)]),
    "2'/m_110": ("Monoclinic canted (C2' || [110], sig_110) — allows both, chi_zx = -chi_zy",
                 [(C2D, -1), (SIGD, 1)]),
    "m'":       ("Single antiunitary mirror sig_b' (perp b; M_a, M_c & H // a allowed)",
                 [(SIGY, -1)]),
    "m'_x":     ("Single antiunitary mirror sig_a' (perp a; M_b, M_c & H // b allowed)",
                 [(SIGX, -1)]),
    "m'_z":     ("Single antiunitary mirror sig_c' (perp c; forbids planar B-odd)",
                 [(SIGZ, -1)]),
    "2'":       ("Single antiunitary C2' || a (M_b, M_c & H // b allowed)",
                 [(C2X, -1)]),
    "2'_y":     ("Single antiunitary C2' || b (M_a, M_c & H // a allowed)",
                 [(C2Y, -1)]),
    "2'_z":     ("Single antiunitary C2' || c (forbids planar B-odd)",
                 [(C2Z, -1)]),
}


def monomials_of_degree(d: int) -> list[tuple[int, int, int]]:
    out = []
    for a in range(d, -1, -1):
        for b in range(d - a, -1, -1):
            c = d - a - b
            out.append((a, b, c))
    return out


def compute_invariants(
    group: list[tuple[sp.Matrix, int]], degree: int
) -> dict[str, Any]:
    """Compute exact invariant subspace of h_k(B) = sum_m c_{k,m} B^m under
    group elements (R, t).

    Transformation rule for B-odd heat Hall pseudovector h(B) (both h and B
    are axial vectors, so inversion I leaves both unchanged!):
      Unitary (t=+1):      h(B) =  det(R) * R * h(det(R) * R^{-1} B)
      Antiunitary (t=-1):  h(B) = -det(R) * R * h(-det(R) * R^{-1} B)
    Notice for odd degree d, h(-det(R)*R^{-1} B) = -h(det(R)*R^{-1} B), so the
    two minus signs cancel and the magnetic group acts via its unitary-projected
    axial representation (identical to the parent crystallographic point group
    for ALL odd d!). Spatial inversion I = -I_3 has det(I) * I = +I_3, so it is
    trivial for both h and B. For d = 0 (spontaneous/zero-field anomalous thermal
    Hall), antiunitary T*R gives -det(R) * R * h(0) = h(0), distinguishing
    magnetic from grey groups.
    """
    bx, by, bz = sp.symbols("Bx By Bz")
    Bvec = sp.Matrix([bx, by, bz])
    monoms = monomials_of_degree(degree)
    n_mon = len(monoms)
    n_vars = 3 * n_mon

    # Build basis of coefficient vector space symbolically via exact linear constraints
    # For efficiency on degree 3 & 5, build sparse constraint rows using Poly dict.
    coeffs = sp.symbols(f"c0:{n_vars}")
    h_expr = []
    for k in range(3):
        p = sp.Integer(0)
        for j, (a, b, c) in enumerate(monoms):
            p += coeffs[k * n_mon + j] * bx**a * by**b * bz**c
        h_expr.append(p)
    h_vec = sp.Matrix(h_expr)

    # Use only a minimal check on generators (equivalent to full group!)
    # Wait: verify with full group closure on degree 0, 1 and generators+full
    # equivalence check in main.
    eqs: list[sp.Expr] = []
    for R, t in group:
        detR = int(R.det())
        Rinv = R.T  # R is orthogonal (in O(3))
        if t == 1:
            Bsub = detR * Rinv * Bvec
            sgn = detR
        else:
            Bsub = -detR * Rinv * Bvec
            sgn = -detR
        subs_map = {bx: Bsub[0], by: Bsub[1], bz: Bsub[2]}
        h_trans = sgn * R * h_vec.subs(subs_map, simultaneous=True)
        for k in range(3):
            diff = sp.expand(h_trans[k] - h_vec[k])
            if diff != 0:
                poly = sp.Poly(diff, bx, by, bz)
                for cf in poly.coeffs():
                    if cf != 0:
                        eqs.append(cf)

    # Solve homogeneous linear system in exact arithmetic
    if eqs:
        A, _ = sp.linear_eq_to_matrix(eqs, list(coeffs))
        null_basis = A.nullspace()
    else:
        null_basis = [sp.eye(n_vars).col(i) for i in range(n_vars)]

    # Reconstruct basis polynomial vectors and test planar components
    basis_hz_Bx: list[sp.Expr] = []
    basis_hz_By: list[sp.Expr] = []
    basis_hz_Bz: list[sp.Expr] = []
    basis_hx_Bx: list[sp.Expr] = []
    basis_hz_mixed: list[dict[str, Any]] = []
    for idx, v in enumerate(null_basis):
        hz_expr = sp.Integer(0)
        hx_expr = sp.Integer(0)
        for j, (a, b, c) in enumerate(monoms):
            hz_expr += v[2 * n_mon + j] * bx**a * by**b * bz**c
            hx_expr += v[0 * n_mon + j] * bx**a * by**b * bz**c
        hz_Bx = sp.simplify(hz_expr.subs({by: 0, bz: 0}))
        hz_By = sp.simplify(hz_expr.subs({bx: 0, bz: 0}))
        hz_Bz = sp.simplify(hz_expr.subs({bx: 0, by: 0}))
        hx_Bx = sp.simplify(hx_expr.subs({by: 0, bz: 0}))
        if hz_Bx != 0:
            basis_hz_Bx.append(hz_Bx)
        if hz_By != 0:
            basis_hz_By.append(hz_By)
        if hz_Bz != 0:
            basis_hz_Bz.append(hz_Bz)
        if hx_Bx != 0:
            basis_hx_Bx.append(hx_Bx)
        if sp.simplify(hz_expr) != 0:
            basis_hz_mixed.append({
                "idx": idx,
                "hz": str(sp.simplify(hz_expr)),
                "hz_at_Bx": str(hz_Bx),
                "hz_at_By": str(hz_By),
                "hz_at_Bz": str(hz_Bz),
            })

    # For degree 1, return exact 3x3 susceptibility mask (chi_kl where h_k = chi_kl B_l)
    chi_entries: list[list[str]] = []
    if degree == 1:
        p_syms = sp.symbols(f"a0:{len(null_basis)}")
        M = sp.zeros(3, 3)
        for p, v in zip(p_syms, null_basis):
            for k in range(3):
                for j, (a, b, c) in enumerate(monoms):
                    col = 0 if a == 1 else (1 if b == 1 else 2)
                    M[k, col] += p * v[k * n_mon + j]
        chi_entries = [[str(M[r, c]) for c in range(3)] for r in range(3)]

    return {
        "degree": degree,
        "group_order": len(group),
        "dim_invariants": len(null_basis),
        "allows_hz_Bx_parallel": len(basis_hz_Bx) > 0,
        "allows_hz_By_perp": len(basis_hz_By) > 0,
        "allows_hz_Bz_conv": len(basis_hz_Bz) > 0,
        "allows_hx_Bx_c_axis_planar": len(basis_hx_Bx) > 0,
        "hz_invariants": basis_hz_mixed,
        "chi_mask_d1": chi_entries,
    }


def verify_all_orders_planar_nogo(gens: list[tuple[sp.Matrix, int]]) -> dict[str, Any]:
    """Prove symbolically that for any odd-degree n = 2m+1, a symmetry (R, t)
    satisfying R B_x x_hat = s B_x x_hat (s in {+1, -1}) and det(R) R_{zz} = -s
    forces h_z(B_x, 0, 0) = 0 identically for ALL odd orders (and also check
    even-in-B spontaneous/nonlinear terms).
    """
    Bx = sp.Symbol("Bx")
    s_check = {}
    for label, R, t in [
        ("C2x", C2X, 1),
        ("sig_x", SIGX, 1),
        ("C2y", C2Y, 1),
        ("sig_y", SIGY, 1),
        ("C2x_prime", C2X, -1),
        ("sig_x_prime", SIGX, -1),
        ("C2y_prime", C2Y, -1),
        ("sig_y_prime", SIGY, -1),
    ]:
        detR = int(R.det())
        # Action on axial vector (Bx, 0, 0): B' = t * det(R) * R^T * B
        b_in = sp.Matrix([Bx, 0, 0])
        b_arg = (t * detR) * (R.T * b_in)
        # Check if b_arg is proportional to x_hat
        if b_arg[1] == 0 and b_arg[2] == 0:
            s = int(sp.simplify(b_arg[0] / Bx))
            fac_hz = (t * detR) * int(R[2, 2])
            # Constraint: h_z(Bx) = fac_hz * h_z(s * Bx)
            # For B-odd h_z(-x) = -h_z(x), effective sign is fac_hz * s
            eff_sign_odd = fac_hz * s
            eff_sign_even = fac_hz
            s_check[label] = {
                "R_maps_x_to": s,
                "fac_hz": fac_hz,
                "eff_sign_B_odd": eff_sign_odd,
                "forbids_all_B_odd_hz_Bx": (eff_sign_odd == -1),
                "eff_sign_B_even": eff_sign_even,
                "forbids_all_B_even_hz_Bx": (eff_sign_even == -1),
            }
        # Also check on (0, By, 0)
    by_check = {}
    By = sp.Symbol("By")
    for label, R, t in [
        ("C2x", C2X, 1),
        ("sig_x", SIGX, 1),
        ("C2y", C2Y, 1),
        ("sig_y", SIGY, 1),
        ("C2x_prime", C2X, -1),
        ("sig_x_prime", SIGX, -1),
        ("C2y_prime", C2Y, -1),
        ("sig_y_prime", SIGY, -1),
    ]:
        detR = int(R.det())
        b_in = sp.Matrix([0, By, 0])
        b_arg = (t * detR) * (R.T * b_in)
        if b_arg[0] == 0 and b_arg[2] == 0:
            s = int(sp.simplify(b_arg[1] / By))
            fac_hz = (t * detR) * int(R[2, 2])
            by_check[label] = {
                "R_maps_y_to": s,
                "fac_hz": fac_hz,
                "eff_sign_B_odd": fac_hz * s,
                "forbids_all_B_odd_hz_By": (fac_hz * s == -1),
                "eff_sign_B_even": fac_hz,
                "forbids_all_B_even_hz_By": (fac_hz == -1),
            }
    return {"hz_Bx_rules": s_check, "hz_By_rules": by_check}


def verify_domain_averaging_cancellation() -> dict[str, Any]:
    """Prove symbolically that equal-weight averaging of an arbitrary 3x3
    linear Hall susceptibility tensor chi over the D_4h orbit annihilates ALL
    off-diagonal planar components chi_{zx}, chi_{zy}, chi_{xz}, chi_{yz},
    leaving strictly diag(a_perp, a_perp, a_par).
    """
    syms = sp.Matrix(3, 3, sp.symbols("x0:9"))
    d4h = generate_group([(C4Z, 1), (C2X, 1), (INV, 1)])
    avg = sp.zeros(3, 3)
    for R, _ in d4h:
        detR = int(R.det())
        # Transform axial->axial linear tensor: chi' = det(R)^2 * R chi R^T = R chi R^T
        avg += (detR * detR) * R * syms * R.T
    avg = sp.simplify(avg / len(d4h))
    off_diag_zero = all(avg[i, j] == 0 for i in range(3) for j in range(3) if i != j)
    inplane_equal = sp.simplify(avg[0, 0] - avg[1, 1]) == 0

    # Also test 2-domain twin average (e.g., 90 deg C4z rotation of a C2h_x or Cs_y domain)
    # with population imbalance delta_f = f1 - f2 in [-1, 1]
    f1, f2 = sp.symbols("f1 f2")
    chi_c2h_x = sp.Matrix([[sp.Symbol("a"), 0, 0], [0, sp.Symbol("b"), sp.Symbol("d")],
                           [0, sp.Symbol("e"), sp.Symbol("c")]])
    chi_twin = sp.simplify(f1 * chi_c2h_x + f2 * (C4Z * chi_c2h_x * C4Z.T))
    # Notice: C4z maps y->-x, x->y, so chi_{zy} transforms into chi_{zx}!
    return {
        "d4h_orbit_order": len(d4h),
        "d4h_averaged_chi": [[str(avg[i, j]) for j in range(3)] for i in range(3)],
        "off_diag_identically_zero": bool(off_diag_zero),
        "inplane_diagonal_equal": bool(inplane_equal),
        "c2h_x_plus_c4_twin_chi": [[str(chi_twin[i, j]) for j in range(3)] for i in range(3)],
        "twin_zx_from_zy_ratio": str(sp.simplify(chi_twin[2, 0] / chi_twin[2, 1])),
        "equal_4domain_avg_zero": bool(
            sp.simplify(
                (chi_c2h_x + C4Z * chi_c2h_x * C4Z.T
                 + C4Z**2 * chi_c2h_x * (C4Z**2).T
                 + C4Z**3 * chi_c2h_x * (C4Z**3).T)[2, 0]
            ) == 0
            and sp.simplify(
                (chi_c2h_x + C4Z * chi_c2h_x * C4Z.T
                 + C4Z**2 * chi_c2h_x * (C4Z**2).T
                 + C4Z**3 * chi_c2h_x * (C4Z**3).T)[2, 1]
            ) == 0
        ),
    }


def main() -> None:
    enforce_no_optimize()
    flint.ctx.dps = 80

    # 1. All 32 crystallographic grey point groups (d=1 and d=3)
    crystal_results: dict[str, Any] = {}
    orders_ok = True
    planar_par_allowed_d1: list[str] = []
    planar_perp_allowed_d1: list[str] = []
    planar_par_allowed_d3: list[str] = []
    planar_perp_allowed_d3: list[str] = []

    for name, gens in CRYSTAL_32.items():
        grp = generate_group([(g, 1) for g in gens])
        if len(grp) != EXPECTED_ORDERS_32[name]:
            orders_ok = False
        inv1 = compute_invariants(grp, 1)
        inv3 = compute_invariants(grp, 3)
        if inv1["allows_hz_Bx_parallel"]:
            planar_par_allowed_d1.append(name)
        if inv1["allows_hz_By_perp"]:
            planar_perp_allowed_d1.append(name)
        if inv3["allows_hz_Bx_parallel"]:
            planar_par_allowed_d3.append(name)
        if inv3["allows_hz_By_perp"]:
            planar_perp_allowed_d3.append(name)
        crystal_results[name] = {
            "order": len(grp),
            "expected_order": EXPECTED_ORDERS_32[name],
            "d1_dim": inv1["dim_invariants"],
            "d1_hz_Bx": inv1["allows_hz_Bx_parallel"],
            "d1_hz_By": inv1["allows_hz_By_perp"],
            "d1_hz_Bz": inv1["allows_hz_Bz_conv"],
            "d1_chi_mask": inv1["chi_mask_d1"],
            "d3_dim": inv3["dim_invariants"],
            "d3_hz_Bx": inv3["allows_hz_Bx_parallel"],
            "d3_hz_By": inv3["allows_hz_By_perp"],
            "d3_hz_Bz": inv3["allows_hz_Bz_conv"],
        }

    # Check degree 5 explicitly for D4h and D2h
    d4h_grp = generate_group([(g, 1) for g in CRYSTAL_32["D4h"]])
    d2h_grp = generate_group([(g, 1) for g in CRYSTAL_32["D2h"]])
    d4h_d5 = compute_invariants(d4h_grp, 5)
    d2h_d5 = compute_invariants(d2h_grp, 5)

    # 2. In-plane oriented low-symmetry subgroups (crucial for planar-parallel vs planar-perp!)
    inplane_results: dict[str, Any] = {}
    for name, gens in IN_PLANE_GROUPS.items():
        grp = generate_group([(g, 1) for g in gens])
        inv1 = compute_invariants(grp, 1)
        inv3 = compute_invariants(grp, 3)
        inplane_results[name] = {
            "order": len(grp),
            "d1_dim": inv1["dim_invariants"],
            "d1_hz_Bx": inv1["allows_hz_Bx_parallel"],
            "d1_hz_By": inv1["allows_hz_By_perp"],
            "d1_hz_Bz": inv1["allows_hz_Bz_conv"],
            "d1_chi_mask": inv1["chi_mask_d1"],
            "d3_dim": inv3["dim_invariants"],
            "d3_hz_Bx": inv3["allows_hz_Bx_parallel"],
            "d3_hz_By": inv3["allows_hz_By_perp"],
        }

    # 3. Magnetic point groups (d = 0 spontaneous + d = 1 + d = 3)
    mag_results: dict[str, Any] = {}
    for name, (desc, gens) in MAG_GROUPS.items():
        grp = generate_group(gens)
        inv0 = compute_invariants(grp, 0)
        inv1 = compute_invariants(grp, 1)
        inv3 = compute_invariants(grp, 3)
        mag_results[name] = {
            "description": desc,
            "order": len(grp),
            "d0_dim": inv0["dim_invariants"],
            "d0_spont_hz": any(
                sp.sympify(e["hz"]) != 0 for e in inv0["hz_invariants"]
            ),
            "d0_hz_exprs": [e["hz"] for e in inv0["hz_invariants"]],
            "d1_dim": inv1["dim_invariants"],
            "d1_hz_Bx": inv1["allows_hz_Bx_parallel"],
            "d1_hz_By": inv1["allows_hz_By_perp"],
            "d1_hz_Bz": inv1["allows_hz_Bz_conv"],
            "d1_chi_mask": inv1["chi_mask_d1"],
            "d3_dim": inv3["dim_invariants"],
            "d3_hz_Bx": inv3["allows_hz_Bx_parallel"],
            "d3_hz_By": inv3["allows_hz_By_perp"],
        }

    # 4. All-orders symbolic no-go rules + domain averaging cancellation
    all_orders = verify_all_orders_planar_nogo([])
    dom_avg = verify_domain_averaging_cancellation()

    # 5. 80-dps Arb experimental misalignment bounds (arXiv:2310.07696 Methods: <= 1 deg)
    deg1_rad = arb_pi() / flint.arb(180)
    sin_1deg = deg1_rad.sin()
    sin_1deg_sq = sin_1deg ** 2
    sin_1deg_cu = sin_1deg ** 3

    # Visually read approximate peak values from arXiv:2310.07696 Figs. 3(c) and 4(c)
    # (Explicitly flagged as approximate plot readings, +-10% uncertainty!)
    ncco_H_a = flint.arb("-1.9")     # W/(K m), ~16 K, 15 T, Fig 3(c) red curve
    ncco_H_b = flint.arb("-0.45")    # W/(K m), ~20 K, 15 T, Fig 3(c) green curve
    ncco_H_c = flint.arb("-1.4")     # W/(K m), ~22 K, 15 T, Fig 3(c) blue curve
    eu_p21_Ha_T = flint.arb("-0.60") # mW/(K^2 m), ~6 K, 15 T, Fig 4(c) red (plotted x2 -> -1.2/2)
    eu_p21_Hc_T = flint.arb("-1.25") # mW/(K^2 m), ~6 K, 15 T, Fig 4(c) blue

    ratio_ncco_a_c = abs(ncco_H_a / ncco_H_c)
    ratio_ncco_b_c = abs(ncco_H_b / ncco_H_c)
    ratio_eu_a_c = abs(eu_p21_Ha_T / eu_p21_Hc_T)

    # Required polar misalignment angle arcsin(|kappa_planar / kappa_conv|) if ratio <= 1
    asin_ncco_b_deg = float((ratio_ncco_b_c.asin() * 180 / arb_pi()).mid().str(15, radius=False))
    asin_eu_a_deg = float((ratio_eu_a_c.asin() * 180 / arb_pi()).mid().str(15, radius=False))

    # Even allowing 10% plot-reading uncertainty (conservative lower bound on ratios)
    ratio_ncco_a_c_lo = ratio_ncco_a_c * flint.arb("0.8")
    ratio_ncco_b_c_lo = ratio_ncco_b_c * flint.arb("0.8")
    ratio_eu_a_c_lo = ratio_eu_a_c * flint.arb("0.8")

    # 6. Check dynamic assertions
    checks = {
        "all_32_group_orders_exact": orders_ok and len(crystal_results) == 32,
        "d4h_forbids_planar_d1_d3_d5": (
            not crystal_results["D4h"]["d1_hz_Bx"]
            and not crystal_results["D4h"]["d1_hz_By"]
            and not crystal_results["D4h"]["d3_hz_Bx"]
            and not crystal_results["D4h"]["d3_hz_By"]
            and not d4h_d5["allows_hz_Bx_parallel"]
            and not d4h_d5["allows_hz_By_perp"]
            and d4h_d5["allows_hz_Bz_conv"]
        ),
        "d2h_forbids_planar_d1_d3_d5": (
            not crystal_results["D2h"]["d1_hz_Bx"]
            and not crystal_results["D2h"]["d1_hz_By"]
            and not crystal_results["D2h"]["d3_hz_Bx"]
            and not crystal_results["D2h"]["d3_hz_By"]
            and not d2h_d5["allows_hz_Bx_parallel"]
            and not d2h_d5["allows_hz_By_perp"]
            and d2h_d5["allows_hz_Bz_conv"]
        ),
        "d4h_d1_dim_2": crystal_results["D4h"]["d1_dim"] == 2,
        "d2h_d1_dim_3": crystal_results["D2h"]["d1_dim"] == 3,
        "d4h_d3_dim_5": crystal_results["D4h"]["d3_dim"] == 5,
        "c2h_x_allows_perp_only": (
            (not inplane_results["C2h_x"]["d1_hz_Bx"])
            and inplane_results["C2h_x"]["d1_hz_By"]
        ),
        "c2h_y_allows_parallel_only": (
            inplane_results["C2h_y"]["d1_hz_Bx"]
            and (not inplane_results["C2h_y"]["d1_hz_By"])
        ),
        "c2h_110_allows_both_planar": (
            inplane_results["C2h_110"]["d1_hz_Bx"]
            and inplane_results["C2h_110"]["d1_hz_By"]
        ),
        "c2h_z_forbids_both_planar": (
            (not inplane_results["C2h_z"]["d1_hz_Bx"])
            and (not inplane_results["C2h_z"]["d1_hz_By"])
        ),
        "cs_x_forbids_parallel_allows_perp": (
            (not inplane_results["Cs_x"]["d1_hz_Bx"])
            and inplane_results["Cs_x"]["d1_hz_By"]
        ),
        "cs_y_allows_parallel_forbids_perp": (
            inplane_results["Cs_y"]["d1_hz_Bx"]
            and (not inplane_results["Cs_y"]["d1_hz_By"])
        ),
        "c2_x_allows_perp_only": (
            (not inplane_results["C2_x"]["d1_hz_Bx"])
            and inplane_results["C2_x"]["d1_hz_By"]
        ),
        "c2_y_allows_parallel_only": (
            inplane_results["C2_y"]["d1_hz_Bx"]
            and (not inplane_results["C2_y"]["d1_hz_By"])
        ),
        "c2_110_allows_both_planar": (
            inplane_results["C2_110"]["d1_hz_Bx"]
            and inplane_results["C2_110"]["d1_hz_By"]
        ),
        "all_orders_c2x_forbids_B_odd_Bx": all_orders["hz_Bx_rules"]["C2x"]["forbids_all_B_odd_hz_Bx"],
        "all_orders_sigx_forbids_B_odd_Bx": all_orders["hz_Bx_rules"]["sig_x"]["forbids_all_B_odd_hz_Bx"],
        "all_orders_sigy_allows_B_odd_Bx": not all_orders["hz_Bx_rules"]["sig_y"]["forbids_all_B_odd_hz_Bx"],
        "all_orders_c2y_allows_B_odd_Bx": not all_orders["hz_Bx_rules"]["C2y"]["forbids_all_B_odd_hz_Bx"],
        "mpmpm_allows_spontaneous_hz": mag_results["m'm'm"]["d0_spont_hz"],
        "4pmpmpm_forbids_planar_B_odd": (
            (not mag_results["4'/m'm'm"]["d1_hz_Bx"])
            and (not mag_results["4'/m'm'm"]["d1_hz_By"])
            and (not mag_results["4'/m'm'm"]["d3_hz_Bx"])
        ),
        "d4h_domain_avg_cancels_planar": dom_avg["off_diag_identically_zero"] and dom_avg["equal_4domain_avg_zero"],
        "misalign_1deg_excluded_ncco_a": bool(ratio_ncco_a_c_lo > sin_1deg),
        "misalign_1deg_excluded_ncco_b": bool(ratio_ncco_b_c_lo > sin_1deg),
        "misalign_1deg_excluded_eu_p21": bool(ratio_eu_a_c_lo > sin_1deg),
        "d4h_d3_hz_has_zero_planar_terms": (
            all(sp.sympify(e["hz_at_Bx"]) == 0 and sp.sympify(e["hz_at_By"]) == 0
                for e in d4h_d5["hz_invariants"])
        ),
        "d4h_c3_standard_axis_forbids_d1_planar": (
            not crystal_results["D3d"]["d1_hz_Bx"]
            and not crystal_results["D6h"]["d1_hz_Bx"]
        ),
        "monoclinic_mag_inplane_settings_allow_planar": (
            (not mag_results["2/m'"]["d1_hz_Bx"]) and (not mag_results["2/m'"]["d1_hz_By"])
            and (not mag_results["2'/m"]["d1_hz_Bx"]) and (not mag_results["2'/m"]["d1_hz_By"])
            and (not mag_results["2'/m'_z"]["d1_hz_Bx"]) and (not mag_results["2'/m'_z"]["d1_hz_By"])
            and mag_results["2/m'_x"]["d1_hz_By"] and (not mag_results["2/m'_x"]["d1_hz_Bx"])
            and mag_results["2/m'_y"]["d1_hz_Bx"] and (not mag_results["2/m'_y"]["d1_hz_By"])
            and mag_results["2'/m_x"]["d1_hz_By"] and (not mag_results["2'/m_x"]["d1_hz_Bx"])
            and mag_results["2'/m_y"]["d1_hz_Bx"] and (not mag_results["2'/m_y"]["d1_hz_By"])
            and mag_results["2'/m'_y"]["d1_hz_Bx"] and (not mag_results["2'/m'_y"]["d1_hz_By"])
            and mag_results["2/m'_110"]["d1_hz_Bx"] and mag_results["2/m'_110"]["d1_hz_By"]
            and mag_results["2'/m_110"]["d1_hz_Bx"] and mag_results["2'/m_110"]["d1_hz_By"]
        ),
    }

    # Check exact equality: for C2x, det=+1, Rzz=-1, Rxx=+1 => eff_sign = -1 (forbidden!).
    # Wait: verify C2x on By: R(0,By,0)=(0,-By,0) => s=-1, fac=-1 => eff=+1 (ALLOWED!).
    assert all_orders["hz_By_rules"]["C2x"]["eff_sign_B_odd"] == 1
    assert all_orders["hz_By_rules"]["C2y"]["eff_sign_B_odd"] == -1
    assert all_orders["hz_By_rules"]["sig_x"]["eff_sign_B_odd"] == 1
    assert all_orders["hz_By_rules"]["sig_y"]["eff_sign_B_odd"] == -1
    checks["all_orders_By_rules_verified"] = True

    all_passed = compute_all_passed(checks)
    assert all_passed, f"Theorem 1 checks failed: {[k for k, v in checks.items() if not v]}"

    payload = {
        "theorem": "T1_planar_THE_onsager_casimir_selection_rules",
        "source_arxiv": "2310.07696v2",
        "orientation_note": (
            "The 32 crystallographic grey point-group table uses the principal-axis || c (unique-axis z) "
            "setting, in which only C1 and Ci allow linear planar kappa_xy(H_x) or kappa_xy(H_y). "
            "Monoclinic groups C2, Cs, C2h and their magnetic counterparts (2/m', 2'/m, 2'/m', 2', m') "
            "DO allow linear planar Hall response when their twofold axis or mirror normal lies in the "
            "ab plane (// a allows H // b; // b allows H // a; // [110] allows both with chi_zx = -chi_zy)."
        ),
        "crystal_32_groups": crystal_results,
        "planar_parallel_allowed_d1_standard_setting": sorted(planar_par_allowed_d1),
        "planar_perp_allowed_d1_standard_setting": sorted(planar_perp_allowed_d1),
        "planar_parallel_allowed_d3_standard_setting": sorted(planar_par_allowed_d3),
        "planar_perp_allowed_d3_standard_setting": sorted(planar_perp_allowed_d3),
        "d4h_d5_summary": {
            "dim": d4h_d5["dim_invariants"],
            "allows_hz_Bx": d4h_d5["allows_hz_Bx_parallel"],
            "allows_hz_By": d4h_d5["allows_hz_By_perp"],
            "allows_hz_Bz": d4h_d5["allows_hz_Bz_conv"],
            "hz_terms": [e["hz"] for e in d4h_d5["hz_invariants"]],
        },
        "d2h_d5_summary": {
            "dim": d2h_d5["dim_invariants"],
            "allows_hz_Bx": d2h_d5["allows_hz_Bx_parallel"],
            "allows_hz_By": d2h_d5["allows_hz_By_perp"],
            "allows_hz_Bz": d2h_d5["allows_hz_Bz_conv"],
            "hz_terms": [e["hz"] for e in d2h_d5["hz_invariants"]],
        },
        "in_plane_oriented_subgroups": inplane_results,
        "cuprate_magnetic_point_groups": mag_results,
        "all_orders_axis_nogo_rules": all_orders,
        "domain_averaging_theorem": dom_avg,
        "misalignment_bound_80dps": {
            "delta_theta_deg_max_paper": 1.0,
            "sin_1deg": arb_to_float(sin_1deg),
            "sin_1deg_80dps_prefix": sin_1deg.str(30, radius=False),
            "sin_1deg_sq": arb_to_float(sin_1deg_sq),
            "sin_1deg_cu": arb_to_float(sin_1deg_cu),
            "plot_readings_note": (
                "Approximate peak readings from rendered PNGs of arXiv:2310.07696v2 "
                "Fig. 3(c) and Fig. 4(c); conservative -20% ratio factor checked."
            ),
            "ncco_x004_15T": {
                "kappa_xy_H_a_WmK_approx": -1.9,
                "kappa_xy_H_b_WmK_approx": -0.45,
                "kappa_xy_H_c_WmK_approx": -1.4,
                "ratio_a_over_c_approx": arb_to_float(ratio_ncco_a_c),
                "ratio_b_over_c_approx": arb_to_float(ratio_ncco_b_c),
                "exclusion_factor_vs_sin1deg_a": arb_to_float(ratio_ncco_a_c / sin_1deg),
                "exclusion_factor_vs_sin1deg_b": arb_to_float(ratio_ncco_b_c / sin_1deg),
                "conservative_exclusion_a": arb_to_float(ratio_ncco_a_c_lo / sin_1deg),
                "conservative_exclusion_b": arb_to_float(ratio_ncco_b_c_lo / sin_1deg),
                "required_tilt_deg_b_if_linear": asin_ncco_b_deg,
                "exceeds_conv_H_a_unexplainable_by_any_tilt": bool(ratio_ncco_a_c > 1),
            },
            "eu_lsco_p021_15T_6K": {
                "kappa_xy_over_T_H_a_mWK2m_approx": -0.60,
                "kappa_xy_over_T_H_c_mWK2m_approx": -1.25,
                "ratio_a_over_c_approx": arb_to_float(ratio_eu_a_c),
                "exclusion_factor_vs_sin1deg": arb_to_float(ratio_eu_a_c / sin_1deg),
                "conservative_exclusion": arb_to_float(ratio_eu_a_c_lo / sin_1deg),
                "required_tilt_deg_if_linear": asin_eu_a_deg,
            },
        },
        "checks": checks,
        "all_passed": all_passed,
    }
    write_json(repo_root() / "data" / "results_t1.json", payload)
    print(f"[T1] PASS ({sum(checks.values())}/{len(checks)} checks); "
          f"D4h d1={crystal_results['D4h']['d1_dim']} d3={crystal_results['D4h']['d3_dim']} "
          f"d5={d4h_d5['dim_invariants']}; sin(1 deg)={arb_to_float(sin_1deg):.10f}")


if __name__ == "__main__":
    main()
