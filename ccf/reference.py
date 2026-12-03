"""CVXPY reference formulation of CCFProblem, used only to verify the hand-written ADMM."""
from __future__ import annotations

import time

import cvxpy as cp
import numpy as np

from .admm import CCFProblem
from .operators import first_difference, jerk_operator


def solve_reference(prob: CCFProblem, solver: str = "CLARABEL", **kw):
    H, d = prob.H, prob.d
    D1, J = first_difference(H), jerk_operator(H)
    P = cp.Variable((H, d))
    V = D1 @ P
    A = J @ P - prob.c
    obj = 0.5 * cp.sum(cp.multiply(prob.w[:, None], cp.square(V - prob.rbar)))
    obj += 0.5 * prob.reg * cp.sum_squares(V) + 0.5 * prob.lam * cp.sum_squares(A)
    if prob.mu > 0:
        obj += prob.mu * cp.sum(cp.abs(A))
    cons = []
    E = P - prob.center
    for g, cols in enumerate(prob.groups):
        for t in range(H):
            r = prob.radius[t, g]
            if np.isinf(r):
                continue
            if prob.norm == "l2":
                cons.append(cp.norm(E[t, cols], 2) <= r)
            else:
                cons.append(cp.abs(E[t, cols]) <= r)
    if np.isfinite(prob.vmax):
        cons.append(cp.abs(V) <= prob.vmax)
    pr = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.perf_counter()
    pr.solve(solver=solver, **kw)
    wall = time.perf_counter() - t0
    return {
        "p": P.value, "objective": pr.value, "status": pr.status, "wall_time": wall,
        "solver_time": pr.solver_stats.solve_time, "problem": pr, "constraints": cons,
    }
