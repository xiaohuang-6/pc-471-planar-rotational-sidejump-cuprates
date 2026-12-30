"""Shared runtime guards, exact SI constants, and Arb utilities for PC-471.

Refuses Python optimization (-O / -OO / PYTHONOPTIMIZE) with literal exit code 2.
All constants are exact SI 2019 redefinition values or CODATA 2022 values cited
to NIST SP 961 / Tiecke / Mohr et al. Rev. Mod. Phys. (2025).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import flint
import mpmath


def enforce_no_optimize() -> None:
    """Exit with literal code 2 if Python optimization flags are active."""
    opt_env = os.environ.get("PYTHONOPTIMIZE", "")
    if (not __debug__) or (sys.flags.optimize > 0) or (opt_env not in ("", "0")):
        sys.stderr.write(
            "ERROR: Optimization mode (-O / PYTHONOPTIMIZE) is forbidden; "
            "all assertions and dynamic verification checks must execute.\n"
        )
        raise SystemExit(2)


# Exact SI (2019 redefinition) and CODATA 2022 constants (80-digit decimal strings)
flint.ctx.dps = 80
mpmath.mp.dps = 80

CONST_STR: dict[str, str] = {
    "h_Js": "6.62607015e-34",          # exact SI 2019
    "e_C": "1.602176634e-19",          # exact SI 2019
    "kB_JK": "1.380649e-23",           # exact SI 2019
    "c_ms": "299792458",               # exact SI 2019
    "m_e_kg": "9.1093837139e-31",      # CODATA 2022 (u_r = 3.1e-10)
    "u_kg": "1.66053906892e-27",       # CODATA 2022 (atomic mass constant)
    "eps0_Fm": "8.8541878188e-12",     # CODATA 2022
    "A_Cu_u": "63.546",                # IUPAC standard atomic weight of Cu
    "A_O_u": "15.999",                 # IUPAC standard atomic weight of O
    "A_La_u": "138.90547",             # IUPAC La
    "A_Nd_u": "144.242",               # IUPAC Nd
    "A_Sr_u": "87.62",                 # IUPAC Sr
    "A_Cl_u": "35.45",                 # IUPAC Cl
    "A_Ca_u": "40.078",                # IUPAC Ca
}


def arb_const(key: str) -> flint.arb:
    return flint.arb(CONST_STR[key])


def arb_pi() -> flint.arb:
    return flint.arb.pi()


def arb_hbar() -> flint.arb:
    return arb_const("h_Js") / (2 * arb_pi())


def arb_muB() -> flint.arb:
    return arb_const("e_C") * arb_hbar() / (2 * arb_const("m_e_kg"))


def arb_to_float(x: flint.arb) -> float:
    return float(mpmath.mpf(x.str(40, radius=False)))


def arb_mid_rad_str(x: flint.arb, digits: int = 18) -> dict[str, str]:
    mid = x.mid().str(digits, radius=False)
    rad = x.rad().str(6, radius=False)
    return {"mid": mid, "rad": rad}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    """Convert NumPy scalar types cleanly without requiring numpy import."""
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n"
    path.write_text(text, encoding="utf-8")


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def compute_all_passed(checks: dict[str, bool]) -> bool:
    """Dynamically aggregate verification booleans; never hardcode True."""
    if not checks:
        raise ValueError("Empty checks dictionary")
    return all(bool(v) for v in checks.values())
