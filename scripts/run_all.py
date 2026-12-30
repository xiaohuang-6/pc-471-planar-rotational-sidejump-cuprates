"""Master reproducible runner for PC-471 (OpenRSI Physics Commons).

Refuses Python optimization (-O / -OO / PYTHONOPTIMIZE=1) with literal exit code 2.
Runs all 5 theorem scripts, builds & runs the zero-warning ISO C++17 cross-check,
runs the dynamic primary-source audit, runs all tamper tests, and emits data/manifest.json.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_guard import enforce_no_optimize, repo_root, sha256_file, write_json


def run_step(cmd: list[str], cwd: Path, stdout_path: Path | None = None) -> None:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if stdout_path is not None:
        with stdout_path.open("w", encoding="utf-8") as f:
            r = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.PIPE, text=True)
    else:
        r = subprocess.run(cmd, cwd=cwd, env=env, text=True)
    if r.returncode != 0:
        err = r.stderr if stdout_path is not None else ""
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}\n{err}")


def main() -> None:
    enforce_no_optimize()
    root = repo_root()
    py = sys.executable

    # 1. Run Theorems 1-5
    for i in range(1, 6):
        run_step([py, "-B", str(root / "scripts" / f"prove_theorem_{i}.py")], root)
        sys.stdout.flush()

    # 2. Compile & execute zero-warning ISO C++17 cross-check in temp dir (zero binaries left in repo!)
    with tempfile.TemporaryDirectory() as tmpd:
        exe = Path(tmpd) / "crosscheck_pc471"
        run_step(
            [
                "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                str(root / "cpp" / "crosscheck_pc471.cpp"),
                "-o", str(exe), "-lm",
            ],
            root,
        )
        run_step([str(exe)], root, stdout_path=root / "data" / "cpp_crosscheck.json")

    # 3. Dynamic primary-source & Python-vs-C++17 audit
    run_step([py, "-B", str(root / "scripts" / "audit_sources.py")], root)

    # 4. Tamper tests (avoid recursion via env guard? No, tamper_tests calls run_all -O which exits 2 immediately!)
    if os.environ.get("PC471_SKIP_TAMPER") != "1":
        run_step([py, "-B", str(root / "scripts" / "tamper_tests.py")], root)

    # 5. Build deterministic manifest.json (SHA-256 of every output JSON; zero timestamps!)
    outputs = [
        "data/results_t1.json",
        "data/results_t2.json",
        "data/results_t3.json",
        "data/results_t4.json",
        "data/results_t5.json",
        "data/cpp_crosscheck.json",
        "data/audit_summary.json",
        "data/tamper_results.json",
    ]
    hashes = {}
    for rel in outputs:
        p = root / rel
        if p.exists():
            hashes[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    write_json(root / "data" / "manifest.json", {
        "problem": "PC-471",
        "id": "PC-000471",
        "python_version": sys.version.split()[0],
        "cpp_flags": "-std=c++17 -O2 -Wall -Wextra -Werror",
        "artifacts": hashes,
    })
    print("[RUN_ALL] COMPLETE — manifest.json written with", len(hashes), "artifacts.")


if __name__ == "__main__":
    main()
