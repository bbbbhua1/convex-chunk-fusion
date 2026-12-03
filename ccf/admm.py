"""Structure-exploiting ADMM for convex chunk fusion (CCF).

Problem solved (one instance per re-planning instant, H steps, d action dimensions):

    minimize_p   1/2 sum_t w_t ||(D1 p)_t - rbar_t||^2 + reg/2 ||D1 p||^2
                 + lam/2 ||J p - c||_F^2 + mu ||J p - c||_1
    subject to   p_{t,G} - m_{t,G} in T_{t,G}      (trust region, every step t and group G)
                 |D1 p| <= vmax                   (command limits)

with T_{t,G} = {e : ||e||_2 <= r_{t,G}} (second-order cone, norm="l2") or
     T_{t,G} = {e : ||e||_inf <= r_{t,G}} (box, norm="linf").

Splitting:  z1 = p - m,  z2 = D1 p,  z3 = J p - c  (z3 only when mu > 0).
The p-update is a linear system with the matrix

    K = D1' diag(w + reg) D1 + lam J'J + rho1 I + rho2 D1'D1 + rho3 J'J ,

which is symmetric positive definite and *banded* (half-bandwidth 3) and identical for all d
columns. It is factorised once (O(H) with a banded Cholesky) and reused across iterations and,
when the problem data keep their shape, across re-planning instants. The z-updates are
closed-form projections / soft-thresholding. All code in this file is original.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded

from .operators import first_difference, jerk_operator, to_upper_banded


@dataclass
class CCFProblem:
    rbar: np.ndarray                 # (H, d) fidelity target for the commands
    w: np.ndarray                    # (H,) fidelity weights (>= 0)
    lam: float                       # jerk weight (> 0 unless w > 0 everywhere)
    c: np.ndarray                    # (H, d) boundary vector from executed history
    center: np.ndarray               # (H, d) trust-region centre in cumulative coordinates
    radius: np.ndarray               # (H, n_groups) trust-region radii (np.inf = no constraint)
    groups: Sequence[Sequence[int]]  # column index sets that share one trust-region norm
    norm: str = "l2"                 # "l2" (SOC) or "linf" (box)
    vmax: float = np.inf             # command limit |v| <= vmax
    mu: float = 0.0                  # l1-jerk (total-variation) weight
    reg: float = 0.0                 # small ridge on the commands

    @property
    def H(self) -> int:
        return self.rbar.shape[0]

    @property
    def d(self) -> int:
        return self.rbar.shape[1]


@dataclass
class ADMMSettings:
    rho: object = "auto"          # float, or "auto" = sqrt(lmin * lmax) of the cost Hessian (Ghadimi et al., 2015)
    alpha: float = 1.6            # over-relaxation parameter in (0, 2)
    eps_abs: float = 1e-6
    eps_rel: float = 1e-6
    max_iter: int = 4000
    adaptive_rho: bool = True
    adapt_every: int = 25
    backend: str = "auto"         # "banded", "dense" or "auto"
    record_history: bool = False


@dataclass
class ADMMResult:
    p: np.ndarray
    v: np.ndarray
    z: List[np.ndarray]
    y: List[np.ndarray]           # unscaled dual variables (rho * u) for each block
    iterations: int
    converged: bool
    objective: float
    solve_time: float
    n_factorizations: int
    tr_multipliers: np.ndarray    # (H, n_groups) dual-norm of the trust-region multipliers
    history: dict = field(default_factory=dict)


class _Factor:
    """Cached factorisation of K (banded Cholesky or dense inverse)."""

    def __init__(self, K: np.ndarray, backend: str):
        H = K.shape[0]
        if backend == "auto":
            backend = "dense" if H <= 32 else "banded"
        self.backend = backend
        if backend == "banded":
            self.cb = cholesky_banded(to_upper_banded(K, 3), lower=False)
        elif backend == "dense":
            self.Kinv = np.linalg.inv(K)
        else:
            raise ValueError(backend)

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        if self.backend == "banded":
            return cho_solve_banded((self.cb, False), rhs)
        return self.Kinv @ rhs


def project_trust_region(x: np.ndarray, radius: np.ndarray, groups, norm: str) -> np.ndarray:
    """Euclidean projection of x (H, d) onto prod_{t,G} T_{t,G} centred at zero."""
    out = x.copy()
    for g, cols in enumerate(groups):
        r = radius[:, g]
        if np.all(np.isinf(r)):
            continue
        e = x[:, cols]
        if norm == "l2":
            nrm = np.linalg.norm(e, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                scale = np.where(nrm > r, r / np.maximum(nrm, 1e-300), 1.0)
            out[:, cols] = e * scale[:, None]
        elif norm == "linf":
            rr = np.minimum(r, 1e300)[:, None]
            out[:, cols] = np.clip(e, -rr, rr)
        else:
            raise ValueError(norm)
    return out


def _soft(x: np.ndarray, kappa: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - kappa, 0.0)


class BandedADMM:
    """ADMM solver for CCFProblem. Re-usable across instances with equal (H, w, lam, reg, rho)."""

    def __init__(self, settings: Optional[ADMMSettings] = None):
        self.s = settings or ADMMSettings()
        self._cache_key = None
        self._factor = None
        self.n_factorizations = 0

    # ------------------------------------------------------------------ helpers
    def _build_K(self, prob: CCFProblem, rhos) -> np.ndarray:
        H = prob.H
        D1, J = first_difference(H), jerk_operator(H)
        K = D1.T @ np.diag(prob.w + prob.reg) @ D1 + prob.lam * (J.T @ J)
        K += rhos[0] * np.eye(H)
        if rhos[1] > 0:
            K += rhos[1] * (D1.T @ D1)
        if rhos[2] > 0:
            K += rhos[2] * (J.T @ J)
        return K

    def auto_rho(self, prob: CCFProblem) -> float:
        """Optimal fixed penalty for ADMM on a strongly convex QP whose constraint block is the
        identity (Ghadimi, Teixeira, Shames & Johansson, IEEE TAC 2015): rho* = sqrt(lmin lmax)
        of the cost Hessian P0 = D1' diag(w + reg) D1 + lam J'J."""
        key = (prob.H, prob.w.tobytes(), float(prob.lam), float(prob.reg))
        if getattr(self, "_rho_key", None) != key:
            H = prob.H
            D1, J = first_difference(H), jerk_operator(H)
            P0 = D1.T @ np.diag(prob.w + prob.reg) @ D1 + prob.lam * (J.T @ J)
            ev = np.linalg.eigvalsh(P0)
            self._rho_val = float(np.sqrt(max(ev[0], 1e-12) * ev[-1]))
            self._rho_key = key
        return self._rho_val

    def _factorize(self, prob: CCFProblem, rhos):
        key = (prob.H, prob.w.tobytes(), float(prob.lam), float(prob.reg), tuple(rhos))
        if key != self._cache_key:
            self._factor = _Factor(self._build_K(prob, rhos), self.s.backend)
            self._cache_key = key
            self.n_factorizations += 1
        return self._factor

    # ------------------------------------------------------------------ solve
    def solve(self, prob: CCFProblem, warm: Optional[dict] = None) -> ADMMResult:
        s = self.s
        t0 = time.perf_counter()
        H, d = prob.H, prob.d
        D1, J = first_difference(H), jerk_operator(H)
        use_box = np.isfinite(prob.vmax)
        use_l1 = prob.mu > 0
        if warm is not None and "rho" in warm:
            rho = warm["rho"]
        else:
            rho = self.auto_rho(prob) if s.rho == "auto" else float(s.rho)
        rhos = [rho, rho if use_box else 0.0, rho if use_l1 else 0.0]
        fac = self._factorize(prob, rhos)

        q = -(D1.T @ (prob.w[:, None] * prob.rbar)) - prob.lam * (J.T @ prob.c)
        m = prob.center

        # ---- initial point (cold start at the trust-region centre)
        if warm is not None:
            p = warm["p"].copy()
            z1, z2, z3 = (warm["z"][0].copy(), warm["z"][1].copy(), warm["z"][2].copy())
            u1, u2, u3 = (warm["u"][0].copy(), warm["u"][1].copy(), warm["u"][2].copy())
        else:
            p = m.copy()
            z1 = np.zeros((H, d))
            z2 = np.clip(D1 @ p, -prob.vmax, prob.vmax) if use_box else np.zeros((H, d))
            z3 = (J @ p - prob.c) if use_l1 else np.zeros((H, d))
            u1, u2, u3 = np.zeros((H, d)), np.zeros((H, d)), np.zeros((H, d))

        hist = {"r_prim": [], "r_dual": [], "obj": [], "rho": []} if s.record_history else {}
        a = s.alpha
        converged = False
        k = 0
        n_con = H * d * (1 + int(use_box) + int(use_l1))
        for k in range(1, s.max_iter + 1):
            rhs = -q + rhos[0] * (z1 + m - u1)
            if use_box:
                rhs += rhos[1] * (D1.T @ (z2 - u2))
            if use_l1:
                rhs += rhos[2] * (J.T @ (z3 + prob.c - u3))
            p = fac.solve(rhs)

            Ap1 = p - m
            x1 = a * Ap1 + (1 - a) * z1
            z1_old = z1
            z1 = project_trust_region(x1 + u1, prob.radius, prob.groups, prob.norm)
            u1 = u1 + x1 - z1
            dual = rhos[0] * (z1 - z1_old)
            prim_sq = np.sum((Ap1 - z1) ** 2)
            nAp_sq, nz_sq, nb_sq = np.sum(p ** 2), np.sum(z1 ** 2), np.sum(m ** 2)
            ATy = rhos[0] * u1

            if use_box:
                Ap2 = D1 @ p
                x2 = a * Ap2 + (1 - a) * z2
                z2_old = z2
                z2 = np.clip(x2 + u2, -prob.vmax, prob.vmax)
                u2 = u2 + x2 - z2
                dual = dual + rhos[1] * (D1.T @ (z2 - z2_old))
                prim_sq += np.sum((Ap2 - z2) ** 2)
                nAp_sq += np.sum(Ap2 ** 2)
                nz_sq += np.sum(z2 ** 2)
                ATy = ATy + rhos[1] * (D1.T @ u2)
            if use_l1:
                Jp = J @ p
                Ap3 = Jp - prob.c
                x3 = a * Ap3 + (1 - a) * z3
                z3_old = z3
                z3 = _soft(x3 + u3, prob.mu / rhos[2])
                u3 = u3 + x3 - z3
                dual = dual + rhos[2] * (J.T @ (z3 - z3_old))
                prim_sq += np.sum((Ap3 - z3) ** 2)
                nAp_sq += np.sum(Jp ** 2)
                nz_sq += np.sum(z3 ** 2)
                nb_sq += np.sum(prob.c ** 2)
                ATy = ATy + rhos[2] * (J.T @ u3)

            r_prim = np.sqrt(prim_sq)
            r_dual = np.linalg.norm(dual)
            eps_pri = np.sqrt(n_con) * s.eps_abs + s.eps_rel * np.sqrt(max(nAp_sq, nz_sq, nb_sq))
            eps_dual = np.sqrt(H * d) * s.eps_abs + s.eps_rel * np.linalg.norm(ATy)
            if s.record_history:
                hist["r_prim"].append(r_prim)
                hist["r_dual"].append(r_dual)
                hist["obj"].append(self.objective(prob, p))
                hist["rho"].append(rhos[0])
            if r_prim <= eps_pri and r_dual <= eps_dual:
                converged = True
                break

            # ---- adaptive penalty (normalised residual balancing, cf. OSQP)
            if s.adaptive_rho and k % s.adapt_every == 0:
                num = r_prim / max(np.sqrt(max(nAp_sq, nz_sq, nb_sq)), 1e-12)
                den = r_dual / max(np.linalg.norm(ATy), 1e-12)
                ratio = np.sqrt(num / max(den, 1e-12))
                if ratio > 5.0 or ratio < 0.2:
                    new_rho = float(np.clip(rho * ratio, 1e-6, 1e6))
                    scale = rho / new_rho
                    u1, u2, u3 = u1 * scale, u2 * scale, u3 * scale
                    rho = new_rho
                    rhos = [rho, rho if use_box else 0.0, rho if use_l1 else 0.0]
                    fac = self._factorize(prob, rhos)

        y = [rhos[0] * u1, rhos[1] * u2, rhos[2] * u3]
        mult = np.zeros((H, len(prob.groups)))
        for g, cols in enumerate(prob.groups):
            yg = y[0][:, cols]
            mult[:, g] = np.linalg.norm(yg, axis=1) if prob.norm == "l2" else np.abs(yg).sum(axis=1)
        res = ADMMResult(
            p=p, v=D1 @ p, z=[z1, z2, z3], y=y, iterations=k, converged=converged,
            objective=self.objective(prob, p), solve_time=time.perf_counter() - t0,
            n_factorizations=self.n_factorizations, tr_multipliers=mult, history=hist,
        )
        res.warm = {"p": p, "z": [z1, z2, z3], "u": [u1, u2, u3], "rho": rho}
        return res

    # ------------------------------------------------------------------ utilities
    @staticmethod
    def objective(prob: CCFProblem, p: np.ndarray) -> float:
        H = prob.H
        D1, J = first_difference(H), jerk_operator(H)
        v = D1 @ p
        a = J @ p - prob.c
        val = 0.5 * np.sum(prob.w[:, None] * (v - prob.rbar) ** 2) + 0.5 * prob.reg * np.sum(v ** 2)
        val += 0.5 * prob.lam * np.sum(a ** 2) + prob.mu * np.sum(np.abs(a))
        return float(val)


def kkt_residuals(prob: CCFProblem, res: ADMMResult) -> dict:
    """Primal feasibility and stationarity residuals of an ADMM solution (for verification)."""
    H = prob.H
    D1, J = first_difference(H), jerk_operator(H)
    p = res.p
    v = D1 @ p
    e = p - prob.center
    # primal infeasibility of the trust region and command limits
    proj = project_trust_region(e, prob.radius, prob.groups, prob.norm)
    tr_viol = float(np.max(np.abs(e - proj)))
    box_viol = float(np.max(np.maximum(np.abs(v) - prob.vmax, 0.0))) if np.isfinite(prob.vmax) else 0.0
    # stationarity: grad f + y1 + D1' y2 + J' y3 (+ subgradient of mu||.||_1 absorbed in y3)
    grad = D1.T @ (prob.w[:, None] * (v - prob.rbar)) + prob.reg * (D1.T @ v) + prob.lam * (J.T @ (J @ p - prob.c))
    stat = grad + res.y[0] + D1.T @ res.y[1] + J.T @ res.y[2]
    return {"tr_violation": tr_viol, "box_violation": box_viol, "stationarity": float(np.max(np.abs(stat)))}
