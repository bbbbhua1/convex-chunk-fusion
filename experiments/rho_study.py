"""Iterations of the ADMM under four penalty strategies on random CCF instances (tolerance 1e-5).

Usage: python -m experiments.rho_study OUT_JSON
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from ccf.admm import ADMMSettings  # noqa: E402
from ccf.admm_fast import FastBandedADMM  # noqa: E402
from experiments.test_solver import random_problem  # noqa: E402

STRATEGIES = [("rho=1, fixed", 1.0, False), ("rho=1, adaptive", 1.0, True),
              ("rho*, fixed", "auto", False), ("rho*, adaptive", "auto", True)]


def main():
    rng = np.random.default_rng(1)
    out = {}
    for H in (10, 50):
        probs = [random_problem(rng, H, norm="l2", box=True) for _ in range(100)]
        for label, rho, adapt in STRATEGIES:
            its = []
            for pr in probs:
                r = FastBandedADMM(ADMMSettings(rho=rho, adaptive_rho=adapt, eps_abs=1e-5, eps_rel=1e-5,
                                                max_iter=20000)).solve(pr)
                its.append(r.iterations)
            out[f"H{H}|{label}"] = its
            print(f"H={H:3d} {label:15s} median {np.median(its):6.0f}  p90 {np.percentile(its, 90):6.0f}")
    json.dump(out, open(sys.argv[1], "w"))


if __name__ == "__main__":
    main()
