# Convex Chunk Fusion (CCF)

This repository contains my Fall 2026 course project for *Convex Optimization and Its Applications in Signal Processing*.

**Second-order-cone smoothing of action-chunked vision-language-action policies with a banded ADMM**

![CCF overview](docs_overview.png)

## What this is

A VLA policy such as π0.5 predicts its actions in chunks, and the command jumps every time one chunk hands over to the next. CCF is a small convex layer between the frozen policy and the robot controller. At every chunk switch, it does three things:

1. **Fuse the overlap.** It blends the new chunk with the part of the previous plan that it replaces, using ramp weights.
2. **Minimize jerk across the boundary.** The jerk term also includes the commands that were already executed.
3. **Bound the end-effector drift.** Euclidean trust regions keep the plan close to the policy's own path. These are second-order cones.

Written in cumulative-command coordinates, this is a single SOCP whose matrices are all banded. It is always feasible, has a unique solution and strong duality, and its multipliers give the price of each trust-region constraint. Temporal ensembling (TE), LiPo and each candidate problem of GROOVE belong to the same family of problems.

The SOCP is solved with a hand-written ADMM:

- **Splitting:** every proximal step is closed-form (projection onto SOC balls, clipping, soft-thresholding).
- **Linear system:** it has half-bandwidth 3 and is solved with a banded Cholesky factorization written from scratch and compiled with Numba, so each iteration costs O(n).
- **Penalty:** it is initialized with the rule of Ghadimi et al., then adjusted by residual balancing.
- **Warm start:** each solve starts from the previous solution, shifted by the executed steps.

One solve takes about **1 ms**.

## Results (LIBERO, frozen π0.5, 400 matched episodes per cell)

Jerk ratios are relative to Raw, so lower is smoother; *d* is the inference delay in 50 ms control steps.

| Method | Succ. d=0 | J_tr d=0 | J_rot d=0 | Succ. d=2 | J_tr d=2 | J_rot d=2 | Succ. d=4 | J_tr d=4 | J_rot d=4 | ms/chunk |
|---|---|---|---|---|---|---|---|---|---|---|
| Raw | 98.0 | 1.00 | 1.00 | 97.5 | 1.00 | 1.00 | 98.3 | 1.00 | 1.00 | – |
| TE | 97.5 | 0.84 | 0.79 | 97.5 | 0.87 | 0.85 | 98.3 | 0.92 | 0.90 | – |
| LiPo | 94.3 | 0.56 | 0.41 | 97.8 | 0.62 | 0.49 | 96.5 | 0.78 | 0.69 | 0.65 |
| GROOVE | 97.5 | 0.68 | 0.56 | 97.5 | 0.71 | 0.61 | 98.0 | 0.90 | 0.77 | 3.34 |
| **CCF (ours)** | 96.0 | **0.54** | 0.42 | 97.5 | **0.59** | **0.47** | 96.8 | **0.70** | **0.56** | 0.74 |

CCF removes 30–46% of the translational and 44–58% of the rotational end-effector jerk. Its success rate stays within two points of the unfiltered policy at every delay. Full tables are in `results/tables/`, and the raw summaries are in `results/*.csv` and `results/solver/*.json`.

## Repository layout

```
ccf/
  operators.py     difference operators D1, J and boundary vector c (cumulative-command coordinates)
  admm.py          CCFProblem and the reference NumPy ADMM (banded/dense factor, adaptive rho, KKT check)
  admm_fast.py     Numba-compiled ADMM with a hand-written banded Cholesky factorization
  reference.py     CVXPY formulation of the same problem (used only for verification)
  methods.py       Raw, TE, LiPo, GROOVE (re-implementations from the papers) and CCF
  metrics.py       end-effector jerk metrics
experiments/
  test_solver.py        ADMM vs Clarabel on 150 random instances, plus a check of Lemma 1
  bench_solver.py       compiled vs NumPy equality; run time vs horizon
  rho_study.py          iterations under four penalty rules
  check_sensitivity.py  finite-difference check of Proposition 3 (multiplier = -df*/d eps)
  run_libero.py         closed-loop LIBERO client with inference-delay emulation and noise injection
  launch.py             runs a sweep (methods x delays x noises) over many workers; resumable
  offline_replay.py     open-loop replay of recorded chunk streams (frontier, warm starts)
tools/
  env.sh                paths and environment variables (override PROJ / DATA before sourcing)
  batched_server.py     batched websocket policy server (protocol-compatible with openpi)
  servers.sh            start, stop and inspect policy servers
  run_main.sh, run_replays.sh   main test sweep; open-loop replays
  render_frames.py      replays an episode in LIBERO and saves camera frames
analysis/
  summarize.py, make_tables.py, fig_*.py, dual_auroc_ci.py, style.py, render_and_audit.sh
  qa/                   figure QA scripts (from the nature-figure skill; not part of the method)
sweeps/                 sweep definitions (development grid, main test blocks)
results/                summary tables and solver benchmarks used in the report
```

## Quick start (solver only, CPU)

```bash
pip install -r requirements.txt
```

```python
import numpy as np
from ccf.methods import CCF

ccf = CCF(lam=100, r_tr=0.3, r_rot=0.3, kappa=0, fusion="ramp")   # configuration selected on the dev set
rng = np.random.default_rng(0)
chunk     = rng.normal(0, 0.2, (8, 7))    # valid part of the new chunk, n x 7 (6 EE deltas + gripper)
prev_plan = rng.normal(0, 0.2, (3, 7))    # previous plan on the overlap
executed  = rng.normal(0, 0.2, (20, 7))   # commands executed so far
plan, info = ccf.process(chunk, prev_plan, prev_plan, executed)
print(plan.shape, info["iters"], info["converged"])
print(info["mult_tr"])                    # trust-region multipliers (Proposition 3)
```

The solver experiments need only CPU and run from the repository root:

```bash
python -m experiments.test_solver out/test_solver.json
python -m experiments.bench_solver out/bench
python -m experiments.rho_study out/rho_study.json
python -m experiments.check_sensitivity out/sensitivity.json
```

## Reproducing the closed-loop experiments

The closed-loop runs need a GPU, [openpi](https://github.com/Physical-Intelligence/openpi) with the `pi05_libero` checkpoint, and LIBERO.

1. **Paths.** Put this repository at `$PROJ/code` and openpi at `$PROJ/openpi`. Then set `PROJ` and `DATA` (large files: checkpoints, results, figures) and source the environment file:
   ```bash
   source tools/env.sh
   ```
2. **Environments.**
   - `$PROJ/envs/openpi`: the openpi environment (Python 3.11), for the policy server.
   - `$PROJ/envs/libero`: Python 3.8 with LIBERO, robosuite and the dependencies in `requirements.txt`, for the client.
   - `$PROJ/envs/analysis`: numpy, scipy, pandas, matplotlib and pymupdf, for the tables and figures.
3. **Policy servers.** Start them on GPUs 0 and 1:
   ```bash
   tools/servers.sh batched 32 "0 1"
   ```
4. **Development grid.** This uses initial states 0–1:
   ```bash
   python -m experiments.launch --sweep sweeps/dev.json --ports "8300*12,8301*12"
   ```
5. **Test blocks.** These use initial states 2–11, are run once, and write to `$DATA/results`:
   ```bash
   python sweeps/make_main.py
   tools/run_main.sh
   ```
6. **Tables and figures.**
   ```bash
   python analysis/make_tables.py
   analysis/render_and_audit.sh fig_closed_loop
   ```

## Third-party components and originality

The optimization code in `ccf/` and the experiment, tool and analysis scripts were written for this project. The only exception is `analysis/qa/`, which is used only for figure checks.

LiPo and GROOVE had no public code, so `ccf/methods.py` re-implements both from their papers, with the published constants. The observation preprocessing in `experiments/run_libero.py` follows the LIBERO example of openpi.

Third-party software is used only as infrastructure or for verification:

- **Policy:** the π0.5 checkpoint and the openpi runtime (Apache-2.0).
- **Simulation:** LIBERO, robosuite and MuJoCo.
- **Solvers:** CVXPY with Clarabel and OSQP, used to verify the ADMM and to solve the GROOVE baseline as in its paper.
- **Numerics:** NumPy, SciPy and Numba.
