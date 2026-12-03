"""Verification of the hand-written BandedADMM against an interior-point reference (Clarabel).

Run:  python -m experiments.test_solver      (from the code/ directory)
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, ".")
from ccf.admm import ADMMSettings, BandedADMM, CCFProblem, kkt_residuals  # noqa: E402
from ccf.methods import OverlapTE  # noqa: E402
from ccf.operators import boundary_vector, cumulative  # noqa: E402
from ccf.reference import solve_reference  # noqa: E402

TR, ROT = [0, 1, 2], [3, 4, 5]


def random_problem(rng, H, norm="l2", box=True, mu=0.0, tiny=False, w_scale=1.0):
    d = 6
    # smooth-ish raw chunk with noise, roughly the scale of LIBERO commands (|v| < 1)
    base = np.cumsum(rng.normal(0, 0.15, size=(H, d)), axis=0) * 0.3
    rbar = np.clip(base + rng.normal(0, 0.2, size=(H, d)), -1.0, 1.0)  # centre feasible
    h1, h2 = rng.normal(0, 0.3, d), rng.normal(0, 0.3, d)
    radius = np.column_stack([rng.uniform(0.02, 0.3, H), rng.uniform(0.02, 0.3, H)])
    if tiny:
        radius[: H // 3] = 1e-3
    w = w_scale * rng.uniform(0.2, 2.0, H)
    return CCFProblem(rbar=rbar, w=w, lam=float(rng.uniform(0.5, 20)), c=boundary_vector(H, h1, h2),
                      center=cumulative(rbar), radius=radius, groups=[TR, ROT], norm=norm,
                      vmax=1.0 if box else np.inf, mu=mu)


def main():
    rng = np.random.default_rng(0)
    rows = []
    configs = [
        dict(norm="l2", box=True, mu=0.0), dict(norm="linf", box=True, mu=0.0),
        dict(norm="l2", box=False, mu=0.0), dict(norm="l2", box=True, mu=0.5),
        dict(norm="l2", box=True, mu=0.0, tiny=True), dict(norm="linf", box=True, mu=0.0, w_scale=0.0),
    ]
    for H in (5, 10, 25, 50, 100):
        for cfg in configs:
            for rep in range(5):
                prob = random_problem(rng, H, **cfg)
                solver = BandedADMM(ADMMSettings(eps_abs=1e-8, eps_rel=1e-8, max_iter=20000))
                res = solver.solve(prob)
                ref = solve_reference(prob, solver="CLARABEL")
                assert ref["status"] == "optimal", ref["status"]
                kkt = kkt_residuals(prob, res)
                rel_obj = abs(res.objective - ref["objective"]) / max(1.0, abs(ref["objective"]))
                dist = np.max(np.abs(res.p - ref["p"]))
                rows.append(dict(H=H, **{k: str(v) for k, v in cfg.items()}, rep=rep, iters=res.iterations,
                                 converged=res.converged, rel_obj_gap=rel_obj, max_abs_diff=float(dist),
                                 admm_time=res.solve_time, clarabel_time=ref["solver_time"], **kkt))
    worst = max(r["rel_obj_gap"] for r in rows)
    worst_x = max(r["max_abs_diff"] for r in rows)
    worst_kkt = max(max(r["tr_violation"], r["box_violation"], r["stationarity"]) for r in rows)
    print(f"instances: {len(rows)}  converged: {sum(r['converged'] for r in rows)}")
    print(f"max relative objective gap vs Clarabel: {worst:.2e}")
    print(f"max |p_admm - p_clarabel|: {worst_x:.2e}")
    print(f"max KKT residual: {worst_kkt:.2e}")

    # Lemma 1: temporal ensembling = closed-form minimiser of the weighted fidelity term
    chunk = rng.normal(0, 0.3, size=(10, 7))
    prev = rng.normal(0, 0.3, size=(5, 7))
    te_plan, _ = OverlapTE(m=0.01).process(chunk, prev, prev, np.zeros((0, 7)))
    w0, w1 = 1.0, np.exp(-0.01)
    rbar = chunk[:, :6].copy()
    rbar[:5] = (w0 * prev[:, :6] + w1 * chunk[:5, :6]) / (w0 + w1)
    w = np.ones(10)
    w[:5] = w0 + w1
    prob = CCFProblem(rbar=rbar, w=w, lam=1e-12, c=np.zeros((10, 6)), center=cumulative(rbar),
                      radius=np.full((10, 2), np.inf), groups=[TR, ROT], norm="l2")
    res = BandedADMM(ADMMSettings(eps_abs=1e-10, eps_rel=1e-10)).solve(prob)
    lemma_err = float(np.max(np.abs(res.v - te_plan[:, :6])))
    print(f"Lemma 1 (TE as weighted least squares) max deviation: {lemma_err:.2e}")

    out = {"rows": rows, "lemma1_max_dev": lemma_err, "worst_rel_obj_gap": worst,
           "worst_max_abs_diff": worst_x, "worst_kkt": worst_kkt}
    path = sys.argv[1] if len(sys.argv) > 1 else "test_solver_results.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
