"""Render camera frames of a recorded episode by replaying its executed actions in LIBERO.

The simulator is deterministic given the initial state and the action sequence, so replaying
`executed` from an episode pickle reproduces the closed-loop rollout without the policy server.
Used only to obtain illustrative images for the overview figure.

Usage (libero env):
  python tools/render_frames.py RUN_DIR TAG OUT_DIR --n 5 --res 512
  TAG is e.g. libero_object_t00_e03
"""
from __future__ import annotations

import argparse
import os
import pathlib
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.run_libero import LIBERO_DUMMY_ACTION  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("tag")
ap.add_argument("out_dir")
ap.add_argument("--n", type=int, default=5, help="number of evenly spaced frames")
ap.add_argument("--res", type=int, default=512)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--num_steps_wait", type=int, default=10)
args = ap.parse_args()

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
import imageio  # noqa: E402

ep = pickle.load(open(os.path.join(args.run_dir, "episodes", args.tag + ".pkl"), "rb"))
suite, rest = args.tag.rsplit("_t", 1)
tid, eid = (int(s) for s in rest.split("_e"))
ts = benchmark.get_benchmark_dict()[suite]()
task = ts.get_task(tid)
bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=args.res, camera_widths=args.res)
env.seed(args.seed)
env.reset()
obs = env.set_init_state(ts.get_task_init_states(tid)[eid])
for _ in range(args.num_steps_wait):
    obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

ex = ep["executed"]
T = len(ex)
keep = set(np.linspace(0, T, args.n).round().astype(int).tolist())
os.makedirs(args.out_dir, exist_ok=True)
drift = []
for t in range(T + 1):
    if t in keep:
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        imageio.imwrite(os.path.join(args.out_dir, f"{args.tag}_s{t:03d}.png"), img)
        imageio.imwrite(os.path.join(args.out_dir, f"{args.tag}_s{t:03d}_wrist.png"), wrist)
    if t < len(ep["eef_pos"]):
        drift.append(np.linalg.norm(obs["robot0_eef_pos"] - ep["eef_pos"][t]))
    if t == T:
        break
    obs, _, done, _ = env.step(ex[t].tolist())
print(args.tag, "| task:", task.language, "| steps", T, "| success in log", ep["success"],
      "| max eef drift vs log (m) %.2e" % max(drift))
env.close()
