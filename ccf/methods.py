"""Action-chunk post-processing methods compared in this project.

Every method receives, at the moment a new chunk becomes executable,

    chunk      (n, 7)  valid part of the new raw policy chunk (stale prefix already removed),
    prev_plan  (m, 7)  commands the previous plan had scheduled for the same time steps (m <= n),
    prev_raw   (m, 7)  the previous *raw* chunk for those time steps,
    executed   (k, 7)  every command executed so far in the episode,

and returns a plan (n, 7). Columns 0-2 are translation deltas, 3-5 rotation deltas (axis-angle),
6 is the gripper. The gripper column is never modified (all methods pass the new raw gripper
command through) so that differences between methods come only from the arm motion.

Re-implementations: Temporal Ensembling (Zhao et al., RSS 2023), LiPo (Son & Park, 2025) and
GROOVE (Yun et al., 2026) are written from the papers' descriptions; no code from those works
was available or used. CCF is the method proposed in this project.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .admm import ADMMSettings, BandedADMM, CCFProblem

try:  # compiled solver (same algorithm); fall back to the NumPy reference implementation
    from .admm_fast import FastBandedADMM as _Solver
except Exception:  # pragma: no cover
    _Solver = BandedADMM
from .operators import boundary_vector, cumulative, second_difference

TR, ROT, GRIP = [0, 1, 2], [3, 4, 5], 6
ARM = TR + ROT


def _history(executed: np.ndarray):
    """Last two executed arm commands (zeros when missing)."""
    h1 = executed[-1, :6] if len(executed) >= 1 else np.zeros(6)
    h2 = executed[-2, :6] if len(executed) >= 2 else np.zeros(6)
    return h1, h2


def gripper_window_mask(chunk: np.ndarray, executed: np.ndarray, w_g: int) -> np.ndarray:
    """True for steps within w_g steps of a gripper sign change (incl. change from history)."""
    n = len(chunk)
    g = np.sign(chunk[:, GRIP])
    last = np.sign(executed[-1, GRIP]) if len(executed) else g[0]
    seq = np.concatenate([[last], g])
    change = np.nonzero(seq[1:] != seq[:-1])[0]  # index in chunk where the sign differs
    mask = np.zeros(n, dtype=bool)
    for t in change:
        mask[max(0, t - w_g): min(n, t + w_g + 1)] = True
    return mask


class Method:
    name = "base"

    def reset(self):
        pass

    def process(self, chunk, prev_plan, prev_raw, executed):
        raise NotImplementedError


class Raw(Method):
    """Execute the policy output unchanged (openpi default)."""

    name = "raw"

    def process(self, chunk, prev_plan, prev_raw, executed):
        return chunk.copy(), {}


class OverlapTE(Method):
    """Temporal ensembling restricted to the overlap of consecutive chunks.

    Weights w_i = exp(-m * i) with i = 0 for the older (previous raw) prediction, as in ACT.
    This is the closed-form minimiser of sum_i w_i ||v - a_i||^2 (see Lemma 1 of the report).
    """

    name = "te"

    def __init__(self, m: float = 0.01):
        self.m = m

    def process(self, chunk, prev_plan, prev_raw, executed):
        plan = chunk.copy()
        k = len(prev_raw)
        if k:
            w0, w1 = 1.0, np.exp(-self.m)
            plan[:k, :6] = (w0 * prev_raw[:k, :6] + w1 * chunk[:k, :6]) / (w0 + w1)
        return plan, {}


class LiPo(Method):
    """LiPo: linear blending in the overlap + jerk minimisation within an l_inf perturbation box.

    Delta commands are integrated to cumulative coordinates (as in the GROOVE LiPo adapter);
    bounds 0.4 (blend zone) / 0.06 (remaining path) keep LiPo's 0.02 / 0.003 ratio.
    """

    name = "lipo"

    def __init__(self, eps_blend: float = 0.4, eps_path: float = 0.06, settings: Optional[ADMMSettings] = None):
        self.eps_b, self.eps_p = eps_blend, eps_path
        self.solver = _Solver(settings or ADMMSettings(eps_abs=1e-6, eps_rel=1e-6))

    def process(self, chunk, prev_plan, prev_raw, executed):
        n = len(chunk)
        ref = chunk[:, :6].copy()
        k = len(prev_plan)
        if k:
            alpha = (np.arange(1, k + 1) / (k + 1))[:, None]
            ref[:k] = (1 - alpha) * prev_plan[:k, :6] + alpha * chunk[:k, :6]
        h1, h2 = _history(executed)
        radius = np.full((n, 2), self.eps_p)
        radius[:k] = self.eps_b
        prob = CCFProblem(
            rbar=ref, w=np.zeros(n), lam=1.0, c=boundary_vector(n, h1, h2), center=cumulative(ref),
            radius=radius, groups=[TR, ROT], norm="linf",
        )
        res = self.solver.solve(prob)
        plan = chunk.copy()
        plan[:, :6] = res.v
        return plan, {"iters": res.iterations, "solve_time": res.solve_time, "converged": res.converged}


# ---------------------------------------------------------------------------------- GROOVE
def _groove_frames():
    """Cube reference frame + 13 directional box frames (tight axis first)."""
    frames = [np.eye(3)]
    seen = set()
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                v = np.array([a, b, c], float)
                if not v.any():
                    continue
                key = tuple(v) if tuple(-v) not in seen else None
                if key is None:
                    continue
                seen.add(tuple(v))
                t = v / np.linalg.norm(v)
                ax = np.eye(3)[np.argmin(np.abs(t))]          # coordinate axis least aligned
                s = ax - (ax @ t) * t
                s /= np.linalg.norm(s)
                frames.append(np.stack([t, s, np.cross(t, s)], axis=1))
    assert len(frames) == 14
    return frames


class Groove(Method):
    """GROOVE (re-implementation): 14 box-constrained jerk QPs solved by OSQP + candidate selection."""

    name = "groove"

    def __init__(self, eps0=0.15, eps_tight=0.05, eps_rot=0.15, eps_g=1e-3, w_g=5, C=5,
                 lam_v=5e-9, rho_B=1.5):
        import osqp  # noqa: F401  (imported lazily: only this baseline needs it)
        self.eps0, self.eps_tight, self.eps_rot = eps0, eps_tight, eps_rot
        self.eps_wide = np.sqrt(eps0 ** 3 / eps_tight)
        self.eps_g, self.w_g, self.C, self.lam_v, self.rho_B = eps_g, w_g, C, lam_v, rho_B
        self.frames = _groove_frames()
        self._qp = {}

    def _scalar_qp(self, n):
        """OSQP instance for min 1/2 v'(D2'D2 + lam I)v + q'v  s.t. l <= S v <= u (S = cumsum)."""
        if n not in self._qp:
            import osqp
            import scipy.sparse as sp
            D2 = np.eye(n) - 2 * np.eye(n, k=-1) + np.eye(n, k=-2)
            P = sp.csc_matrix(np.triu(D2.T @ D2 + self.lam_v * np.eye(n)))
            S = sp.csc_matrix(np.tril(np.ones((n, n))))
            solver = osqp.OSQP()
            solver.setup(P=P, q=np.zeros(n), A=S, l=-np.ones(n), u=np.ones(n), verbose=False,
                         eps_abs=1e-6, eps_rel=1e-6, eps_prim_inf=1e-5, eps_dual_inf=1e-5,
                         max_iter=4000, polish=False)
            self._qp[n] = (solver, D2)
        return self._qp[n]

    def _solve_axis(self, r, h1, h2, eta):
        """Scalar QP along one axis. r: raw commands (n,), h1/h2 history scalars, eta (n,) bounds."""
        n = len(r)
        solver, D2 = self._scalar_qp(n)
        b = np.zeros(n)  # D2 v = D2v_core + b (history contributions)
        b[0] = -2 * h1 + h2
        if n > 1:
            b[1] = h1
        q = D2.T @ b
        cr = np.cumsum(r)
        solver.update(q=q, l=cr - eta, u=cr + eta)
        out = solver.solve()
        ok = out.info.status_val in (1, 2)  # solved / solved inaccurate
        return (out.x if ok else r.copy()), ok, out.info.iter

    def process(self, chunk, prev_plan, prev_raw, executed):
        t0 = time.perf_counter()
        n = len(chunk)
        h1, h2 = _history(executed)
        gmask = gripper_window_mask(chunk, executed, self.w_g)
        C = min(self.C, n)
        # rotation (shared across candidates)
        eta_rot = np.where(gmask, self.eps_g, self.eps_rot)
        rot = np.zeros((n, 3))
        valid = True
        iters = 0
        for j in range(3):
            rot[:, j], ok, it = self._solve_axis(chunk[:, 3 + j], h1[3 + j], h2[3 + j], eta_rot)
            valid &= ok
            iters += it
        # translation candidates
        cands, scores = [], []
        for k, Q in enumerate(self.frames):
            if k == 0:
                eta = np.tile(np.full(3, self.eps0), (n, 1))
            else:
                eta = np.tile(np.array([self.eps_tight, self.eps_wide, self.eps_wide]), (n, 1))
            eta[gmask] = self.eps_g
            r_t = chunk[:, :3] @ Q
            h1_t, h2_t = Q.T @ h1[:3], Q.T @ h2[:3]
            vt = np.zeros((n, 3))
            ok_all = True
            for j in range(3):
                vt[:, j], ok, it = self._solve_axis(r_t[:, j], h1_t[j], h2_t[j], eta[:, j])
                ok_all &= ok
                iters += it
            v_world = vt @ Q.T
            e = np.cumsum(v_world - chunk[:, :3], axis=0)
            B = np.abs(e[:C]).sum()
            P = np.linalg.norm(second_difference(v_world, h1[:3], h2[:3])[:C], axis=1).mean()
            cands.append(v_world)
            scores.append((ok_all, B, P))
        plan = chunk.copy()
        ok0, B0, P0 = scores[0]
        if not (ok0 and valid):
            return plan, {"choice": -1, "solve_time": time.perf_counter() - t0, "iters": iters}
        best, best_P = 0, P0
        for k in range(1, 14):
            okk, Bk, Pk = scores[k]
            if okk and Bk <= self.rho_B * max(B0, 1e-12) and Pk < P0 and Pk < best_P:
                best, best_P = k, Pk
        plan[:, :3] = cands[best]
        plan[:, 3:6] = rot
        return plan, {"choice": best, "solve_time": time.perf_counter() - t0, "iters": iters}


# ---------------------------------------------------------------------------------- CCF (ours)
class CCF(Method):
    """Convex chunk fusion (proposed).

    minimise  w/2 sum_t omega_t ||v_t - rbar_t||^2 + lam/2 ||D2 v||^2 + mu ||D2 v||_1
    s.t.      ||e_t^tr||_2 <= r_tr, ||e_t^rot||_2 <= r_rot   (SOC trust regions; exact balls)
              |v| <= vmax
    where rbar fuses the previous plan and the new chunk on their overlap (TE weights), and
    e_t = sum_{i<=t} (v_i - rbar_i) is the cumulative (end-effector position) deviation.
    Solved with the structure-exploiting BandedADMM; factorisations are cached across calls.
    """

    name = "ccf"

    def __init__(self, w_fid=1.0, lam=10.0, mu=0.0, r_tr=0.15, r_rot=0.15, kappa=1.0,
                 norm="l2", eps_g=1e-3, w_g=5, vmax=1.0, warm_start="primal", fusion="avg",
                 r_overlap=None, settings: Optional[ADMMSettings] = None, name: Optional[str] = None):
        self.w_fid, self.lam, self.mu = w_fid, lam, mu
        self.r_tr, self.r_rot, self.kappa, self.norm = r_tr, r_rot, kappa, norm
        self.fusion, self.r_overlap = fusion, r_overlap
        self.eps_g, self.w_g, self.vmax = eps_g, w_g, vmax
        self.warm_start = warm_start
        self.solver = _Solver(settings or ADMMSettings(eps_abs=1e-5, eps_rel=1e-5))
        self._warm = None
        if name:
            self.name = name

    def reset(self):
        self._warm = None

    def build_problem(self, chunk, prev_plan, executed) -> CCFProblem:
        n = len(chunk)
        rbar = chunk[:, :6].copy()
        omega = np.ones(n)
        k = len(prev_plan)
        if k and self.fusion == "ramp":
            # step-dependent TE weights (1 - alpha_k, alpha_k): trust the committed plan first, the new chunk later
            alpha = (np.arange(1, k + 1) / (k + 1))[:, None]
            rbar[:k] = (1 - alpha) * prev_plan[:k, :6] + alpha * chunk[:k, :6]
        elif k and self.kappa > 0:
            rbar[:k] = (chunk[:k, :6] + self.kappa * prev_plan[:k, :6]) / (1 + self.kappa)
            omega[:k] = 1 + self.kappa
        if np.isfinite(self.vmax):  # keeps the trust-region centre feasible => problem always feasible
            rbar = np.clip(rbar, -self.vmax, self.vmax)
        h1, h2 = _history(executed)
        gmask = gripper_window_mask(chunk, executed, self.w_g)
        radius = np.empty((n, 2))
        r_tr = np.full(n, self.r_tr)
        r_rot = np.full(n, self.r_rot)
        if self.r_overlap is not None and k:
            r_tr[:k] = self.r_overlap
            r_rot[:k] = self.r_overlap
        radius[:, 0] = np.where(gmask, self.eps_g, r_tr)
        radius[:, 1] = np.where(gmask, self.eps_g, r_rot)
        return CCFProblem(
            rbar=rbar, w=self.w_fid * omega, lam=self.lam, c=boundary_vector(n, h1, h2),
            center=cumulative(rbar), radius=radius, groups=[TR, ROT], norm=self.norm,
            vmax=self.vmax, mu=self.mu,
        )

    def process(self, chunk, prev_plan, prev_raw, executed):
        prob = self.build_problem(chunk, prev_plan, executed)
        warm = None
        if self.warm_start and self._warm is not None:
            shift = len(executed) - self._warm["n_exec"]
            if 0 <= shift < len(self._warm["v"]):
                warm = _shifted_warm_start(self._warm, shift, prob)
        if warm is not None and self.warm_start == "primal":  # primal-only warm start: fresh duals and penalty
            warm = {"p": warm["p"], "z": warm["z"], "u": [np.zeros_like(u) for u in warm["u"]]}
        res = self.solver.solve(prob, warm=warm)
        self._warm = {"v": res.v, "u": res.warm["u"], "rho": res.warm["rho"], "n_exec": len(executed)}
        plan = chunk.copy()
        plan[:, :6] = res.v
        info = {"iters": res.iterations, "solve_time": res.solve_time, "converged": res.converged,
                "mult_tr": res.tr_multipliers[:, 0].tolist(), "mult_rot": res.tr_multipliers[:, 1].tolist(),
                "objective": res.objective, "warm": warm is not None}
        return plan, info


def _shifted_warm_start(prev: dict, shift: int, prob: CCFProblem) -> dict:
    """Receding-horizon warm start: the previous optimal commands for the not-yet-executed steps,
    completed with the new reference; previous scaled duals shifted by the executed steps."""
    from .admm import project_trust_region
    from .operators import jerk_operator

    H = prob.H
    v_old = prev["v"][shift:]
    k = min(len(v_old), H)
    v0 = prob.rbar.copy()
    v0[:k] = v_old[:k]
    if np.isfinite(prob.vmax):
        v0 = np.clip(v0, -prob.vmax, prob.vmax)
    p0 = cumulative(v0)
    z1 = project_trust_region(p0 - prob.center, prob.radius, prob.groups, prob.norm)
    z3 = jerk_operator(H) @ p0 - prob.c if prob.mu > 0 else np.zeros_like(p0)
    u = []
    for u_old in prev["u"]:
        un = np.zeros((H, prob.d))
        uo = u_old[shift:]
        kk = min(len(uo), H)
        un[:kk] = uo[:kk]
        u.append(un)
    return {"p": p0, "z": [z1, v0.copy(), z3], "u": u, "rho": prev["rho"]}


def make_method(name: str, **kw) -> Method:
    table = {"raw": Raw, "te": OverlapTE, "lipo": LiPo, "groove": Groove, "ccf": CCF}
    return table[name](**kw)
