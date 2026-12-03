"""Linear operators used by convex chunk fusion (CCF).

All trajectories are stored as arrays of shape (H, d): rows are time steps, columns are
action dimensions. The decision variable of every formulation in this package is the
*cumulative* command

    p_t = sum_{i=0}^{t} v_i ,   t = 0, ..., H-1,

where v_t is the (delta end-effector) command executed at step t. In this variable

    v   = D1 p              (first difference, p_{-1} = 0),
    a   = D2 v  = J p - c   (second difference of commands = third difference of p),

and the boundary vector c collects the contribution of the two most recently executed
commands h_{-1}, h_{-2}. Every operator is lower-banded, so every Hessian built from them is
symmetric banded with half-bandwidth 3.
"""
from __future__ import annotations

import numpy as np


def first_difference(H: int) -> np.ndarray:
    """D1 in R^{H x H}: (D1 p)_t = p_t - p_{t-1}, with p_{-1} = 0."""
    return np.eye(H) - np.eye(H, k=-1)


def jerk_operator(H: int) -> np.ndarray:
    """J in R^{H x H}: (J p)_t = p_t - 3 p_{t-1} + 3 p_{t-2} - p_{t-3} (zero padding)."""
    return np.eye(H) - 3.0 * np.eye(H, k=-1) + 3.0 * np.eye(H, k=-2) - np.eye(H, k=-3)


def boundary_vector(H: int, h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """c such that D2 v = J p - c given the last two executed commands.

    h1 = v_{-1} (most recent executed command), h2 = v_{-2}. Shapes (d,).
    D2 v_0 = v_0 - 2 h1 + h2,  D2 v_1 = v_1 - 2 v_0 + h1,  D2 v_t (t>=2) has no history term.
    In p-coordinates: D2 v_0 = p_0 - 2 h1 + h2 and D2 v_1 = p_1 - 3 p_0 + h1, hence
    c_0 = 2 h1 - h2, c_1 = -h1.
    """
    d = h1.shape[0]
    c = np.zeros((H, d))
    if H > 0:
        c[0] = 2.0 * h1 - h2
    if H > 1:
        c[1] = -h1
    return c


def cumulative(v: np.ndarray) -> np.ndarray:
    """p = D1^{-1} v (cumulative sum along time)."""
    return np.cumsum(v, axis=0)


def commands(p: np.ndarray) -> np.ndarray:
    """v = D1 p."""
    v = p.copy()
    v[1:] -= p[:-1]
    return v


def second_difference(v: np.ndarray, h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """D2 v including the executed history (h1 = v_{-1}, h2 = v_{-2})."""
    ext = np.vstack([h2[None], h1[None], v])
    return ext[2:] - 2.0 * ext[1:-1] + ext[:-2]


def to_upper_banded(K: np.ndarray, u: int) -> np.ndarray:
    """Pack a symmetric matrix into LAPACK upper banded storage ab[u + i - j, j] = K[i, j]."""
    n = K.shape[0]
    ab = np.zeros((u + 1, n))
    for k in range(u + 1):  # k-th super-diagonal
        ab[u - k, k:] = np.diagonal(K, offset=k)
    return ab
