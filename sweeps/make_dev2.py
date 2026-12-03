"""Second development round around the best (lam, r, kappa) of round 1: fusion rule and l1 (trend-filtering) weight.

Usage: python sweeps/make_dev2.py '{"lam":100,"r_tr":0.3,"r_rot":0.3,"kappa":0}'
"""
import json
import sys

best = json.loads(sys.argv[1])
variants = {
    "ccf_best": {},
    "ccf_ramp": {"fusion": "ramp"},
    "ccf_l1_lam10_mu0.5": {"lam": 10, "mu": 0.5},
    "ccf_l1_lam1_mu1": {"lam": 1, "mu": 1.0},
}
methods = [{"label": k, "method": "ccf", "kwargs": dict(best, **v)} for k, v in variants.items()]
json.dump({"out_root": "$DATA/results/dev2", "episodes": [0, 1], "delays": [0, 2],
           "noises": [0.0], "methods": methods}, open("sweeps/dev2.json", "w"), indent=1)
print([m["label"] for m in methods])
