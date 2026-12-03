"""Write the main test sweeps (one file per block) from the hyperparameters chosen on the dev set.

Usage: python sweeps/make_main.py   (hyperparameters below were selected on the development set)
"""
import json

ccf = {"lam": 100, "r_tr": 0.3, "r_rot": 0.3, "kappa": 0, "fusion": "ramp"}      # selected (dev rounds 1+2)
ccf_nofuse = {"lam": 100, "r_tr": 0.3, "r_rot": 0.3, "kappa": 0}                   # ablation: no overlap fusion
ccf_l1 = {"lam": 10, "mu": 0.5, "r_tr": 0.3, "r_rot": 0.3, "kappa": 0}             # l1 trend-filtering variant
methods = [
    {"label": "raw", "method": "raw"},
    {"label": "te", "method": "te"},
    {"label": "lipo", "method": "lipo"},
    {"label": "groove", "method": "groove"},
    {"label": "ccf", "method": "ccf", "kwargs": ccf},
    {"label": "ccf_nofuse", "method": "ccf", "kwargs": ccf_nofuse},
    {"label": "ccf_l1", "method": "ccf", "kwargs": ccf_l1},
]
base = {"out_root": "$DATA/results/main", "episodes": list(range(2, 12)), "save_traj": True}
blocks = {"main_d0": {"delays": [0], "noises": [0.0]}, "main_d2": {"delays": [2], "noises": [0.0]},
          "main_d4": {"delays": [4], "noises": [0.0]}, "main_noise": {"delays": [0], "noises": [0.1]}}
for name, b in blocks.items():
    ms = [m for m in methods if m["label"] in ("raw", "te", "lipo", "groove", "ccf")] if name == "main_noise" else methods
    json.dump(dict(base, methods=ms, **b), open(f"sweeps/{name}.json", "w"), indent=1)
print("wrote", list(blocks))
