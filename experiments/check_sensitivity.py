"""Numerical check of Proposition 3: d f*/d eps_k = -nu_k for active SOC trust-region constraints.

For random instances we solve (CCF) to high accuracy, read nu_k = ||y_k^tr|| from the ADMM duals,
and compare with a central finite difference of the optimal value in the radius eps_k.

Usage: python -m experiments.check_sensitivity OUT_JSON
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from ccf.admm import ADMMSettings, BandedADMM  # noqa: E402
from experiments.test_solver import random_problem  # noqa: E402


def fstar(prob):
    st = ADMMSettings(eps_abs=1e-11, eps_rel=1e-11, max_iter=200000)
    return BandedADMM(st).solve(prob)


def main():
    rng = np.random.default_rng(3)
    rows = []
    for rep in range(40):
        H = int(rng.choice([10, 20]))
        prob = random_problem(rng, H, norm="l2", box=False)
        prob.radius *= 0.3  # make several constraints active
        res = fstar(prob)
        nu = res.tr_multipliers[:, 0]
        active = np.nonzero(nu > 1e-4)[0]
        for k in active[:3]:
            h = 1e-4 * prob.radius[k, 0]
            prob_p = _with_radius(prob, k, +h)
            prob_m = _with_radius(prob, k, -h)
            fd = (fstar(prob_p).objective - fstar(prob_m).objective) / (2 * h)
            rows.append({"H": H, "k": int(k), "nu": float(nu[k]), "fd": float(fd),
                         "rel_err": float(abs(fd + nu[k]) / max(abs(nu[k]), 1e-12))})
    err = np.array([r["rel_err"] for r in rows])
    print(f"checked {len(rows)} active constraints; median rel. error {np.median(err):.2e}, max {err.max():.2e}")
    json.dump({"rows": rows, "median_rel_err": float(np.median(err)), "max_rel_err": float(err.max())},
              open(sys.argv[1], "w"), indent=1)


def _with_radius(prob, k, delta):
    import copy
    q = copy.deepcopy(prob)
    q.radius = prob.radius.copy()
    q.radius[k, 0] += delta
    return q


if __name__ == "__main__":
    main()
