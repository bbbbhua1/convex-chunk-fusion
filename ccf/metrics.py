"""Smoothness metrics computed from executed end-effector trajectories (LIBERO runs at 20 Hz)."""
from __future__ import annotations

import numpy as np

DT = 0.05


def quat_mul(a, b):
    """Hamilton product, quaternions in (x, y, z, w) order (robosuite convention)."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def quat_conj(q):
    return np.concatenate([-q[..., :3], q[..., 3:]], axis=-1)


def quat_log(q):
    """Rotation vector (axis * angle) of unit quaternions (x, y, z, w)."""
    q = q * np.sign(q[..., 3:4] + 1e-12)  # shortest rotation
    v = q[..., :3]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., 3:4])
    with np.errstate(invalid="ignore", divide="ignore"):
        axis = np.where(s > 1e-12, v / s, 0.0)
    return axis * ang


def translational_jerk(pos: np.ndarray, dt: float = DT) -> np.ndarray:
    """||third difference of position|| / dt^3 per step (m/s^3)."""
    if len(pos) < 4:
        return np.zeros(0)
    return np.linalg.norm(np.diff(pos, n=3, axis=0), axis=1) / dt ** 3


def rotational_jerk(quat: np.ndarray, dt: float = DT) -> np.ndarray:
    """||second difference of body angular velocity|| / dt^2 per step (rad/s^3)."""
    if len(quat) < 4:
        return np.zeros(0)
    rel = quat_mul(quat_conj(quat[:-1]), quat[1:])
    omega = quat_log(rel) / dt
    return np.linalg.norm(np.diff(omega, n=2, axis=0), axis=1) / dt ** 2


def summarize_episode(eef_pos, eef_quat, cmds, switch_steps, dt: float = DT) -> dict:
    """Episode-level smoothness statistics.

    switch_steps: indices (into cmds) where a new plan started executing.
    """
    jt = translational_jerk(eef_pos, dt)
    jr = rotational_jerk(eef_quat, dt)
    arm = cmds[:, :6]
    d2 = np.linalg.norm(np.diff(arm, n=2, axis=0), axis=1) if len(arm) > 2 else np.zeros(0)
    # d2[i] = v[i+2] - 2 v[i+1] + v[i]; a plan that starts at step s changes v[s-1] -> v[s],
    # which enters d2[s-2] and d2[s-1].
    sw = sorted({i for s in switch_steps if s > 0 for i in (s - 2, s - 1) if 0 <= i < len(d2)})
    inner = np.setdiff1d(np.arange(len(d2)), sw)
    return {
        "jerk_tr_mean": float(jt.mean()) if len(jt) else np.nan,
        "jerk_tr_p95": float(np.percentile(jt, 95)) if len(jt) else np.nan,
        "jerk_rot_mean": float(jr.mean()) if len(jr) else np.nan,
        "jerk_rot_p95": float(np.percentile(jr, 95)) if len(jr) else np.nan,
        "cmd_d2_mean": float(d2.mean()) if len(d2) else np.nan,
        "cmd_d2_switch": float(d2[sw].mean()) if len(sw) else np.nan,
        "cmd_d2_inner": float(d2[inner].mean()) if len(inner) else np.nan,
        "path_length": float(np.linalg.norm(np.diff(eef_pos, axis=0), axis=1).sum()) if len(eef_pos) > 1 else 0.0,
    }
