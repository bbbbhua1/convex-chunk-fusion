"""Solver-level experiments: (1) compiled vs reference ADMM equality, (2) run time versus the
horizon H against Clarabel and OSQP, (3) convergence traces for different penalty strategies.

Run:  python -m experiments.bench_solver OUT_DIR
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from ccf.admm import ADMMSettings, BandedADMM  # noqa: E402
from ccf.admm_fast import FastBandedADMM  # noqa: E402
from ccf.reference import solve_reference  # noqa: E402
from experiments.test_solver import random_problem  # noqa: E402


def equality(rng, n=60):
    worst = 0.0
    for i in range(n):
        H = int(rng.choice([5, 10, 25, 50]))
        cfg = [dict(norm="l2"), dict(norm="linf"), dict(norm="l2", mu=0.3), dict(norm="l2", tiny=True)][i % 4]
        pr = random_problem(rng, H, **cfg)
        st = ADMMSettings(eps_abs=1e-9, eps_rel=1e-9, max_iter=50000)
        a = BandedADMM(st).solve(pr)
        b = FastBandedADMM(st).solve(pr)
        worst = max(worst, float(np.max(np.abs(a.p - b.p))))
    return worst


def timing(rng, Hs, reps=20, tol=1e-5):
    rows = []
    for H in Hs:
        probs = [random_problem(rng, H, norm="l2") for _ in range(reps)]
        fast = FastBandedADMM(ADMMSettings(eps_abs=tol, eps_rel=tol, max_iter=50000))
        slow = BandedADMM(ADMMSettings(eps_abs=tol, eps_rel=tol, max_iter=50000))
        for pr in probs:
            f = fast.solve(pr)
            s = slow.solve(pr) if H <= 200 else None
            ref = solve_reference(pr, solver="CLARABEL")
            # OSQP needs a QP: same instance with the box (linf) trust region
            pr_box = random_problem(rng, H, norm="linf")
            f_box = fast.solve(pr_box)
            osq = solve_reference(pr_box, solver="OSQP", eps_abs=tol, eps_rel=tol, max_iter=50000, polish=False)
            rows.append(dict(
                H=H, fast_time=f.solve_time, fast_iters=f.iterations, slow_time=None if s is None else s.solve_time,
                clarabel_solver_time=ref["solver_time"], clarabel_wall=ref["wall_time"],
                gap_vs_clarabel=abs(f.objective - ref["objective"]) / max(1, abs(ref["objective"])),
                fast_box_time=f_box.solve_time, osqp_solver_time=osq["solver_time"], osqp_wall=osq["wall_time"],
                gap_box_vs_osqp=abs(f_box.objective - osq["objective"]) / max(1, abs(osq["objective"])),
            ))
        print(H, {k: float(np.median([r[k] for r in rows if r["H"] == H and r[k] is not None]))
                  for k in ("fast_time", "fast_iters", "slow_time", "clarabel_solver_time", "osqp_solver_time",
                            "gap_vs_clarabel") if any(r[k] is not None for r in rows if r["H"] == H)}, flush=True)
    return rows


def traces(rng, H=10):
    pr = random_problem(rng, H, norm="l2")
    out = {}
    for label, rho, adapt in [("rho=1, fixed", 1.0, False), ("rho=1, adaptive", 1.0, True),
                              ("rho*, fixed", "auto", False), ("rho*, adaptive", "auto", True)]:
        r = BandedADMM(ADMMSettings(rho=rho, adaptive_rho=adapt, eps_abs=1e-10, eps_rel=1e-10,
                                    max_iter=3000, record_history=True)).solve(pr)
        out[label] = {k: [float(x) for x in v] for k, v in r.history.items()}
    ref = solve_reference(pr, solver="CLARABEL", tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    out["opt_objective"] = float(ref["objective"])
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(7)
    FastBandedADMM().solve(random_problem(rng, 10))  # JIT warm-up
    eq = equality(rng)
    print(f"max |p_fast - p_numpy| = {eq:.2e}")
    rows = timing(rng, [5, 10, 20, 50, 100, 200, 500, 1000])
    tr = traces(rng)
    with open(os.path.join(out_dir, "bench_solver.json"), "w") as f:
        json.dump({"equality_max_diff": eq, "timing": rows, "traces": tr}, f)
    print("saved")


if __name__ == "__main__":
    main()
