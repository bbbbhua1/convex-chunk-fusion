"""Compiled (Numba) version of BandedADMM with a hand-written banded Cholesky factorisation.

Same algorithm and stopping rule as ccf/admm.py; specialised to d = 6 action dimensions split
into the translation group {0,1,2} and the rotation group {3,4,5}. The banded matrix
K (half-bandwidth b = 3) is stored in lower band form  Kb[i, k] = K[i, i - k],  k = 0..b.
Factorisation costs O(H b^2) and each solve O(H b d). All code in this file is original.
"""
from __future__ import annotations

import time
from typing import Optional

import numba as nb
import numpy as np

from .admm import ADMMResult, ADMMSettings, CCFProblem
from .operators import first_difference, jerk_operator

B = 3  # half-bandwidth of every matrix in the problem


def lower_band(K: np.ndarray, b: int = B) -> np.ndarray:
    H = K.shape[0]
    Kb = np.zeros((H, b + 1))
    for k in range(b + 1):
        Kb[k:, k] = np.diagonal(K, offset=-k)
    return Kb


# ----------------------------------------------------------------------------- banded algebra
@nb.njit(cache=True)
def chol_band(Kb):
    """Cholesky K = L L' for symmetric positive definite banded K (lower band storage)."""
    H, b1 = Kb.shape
    b = b1 - 1
    Lb = np.zeros_like(Kb)
    for i in range(H):
        for k in range(max(0, i - b), i + 1):          # column index of L[i, k]
            s = Kb[i, i - k]
            for j in range(max(0, i - b, k - b), k):   # L[i, j] * L[k, j]
                s -= Lb[i, i - j] * Lb[k, k - j]
            if k == i:
                Lb[i, 0] = np.sqrt(s)
            else:
                Lb[i, i - k] = s / Lb[k, 0]
    return Lb


@nb.njit(cache=True)
def solve_band(Lb, rhs, out):
    """Solve (L L') x = rhs column by column (forward then backward substitution)."""
    H, b1 = Lb.shape
    b = b1 - 1
    d = rhs.shape[1]
    for col in range(d):
        for i in range(H):                              # L y = rhs
            s = rhs[i, col]
            for j in range(max(0, i - b), i):
                s -= Lb[i, i - j] * out[j, col]
            out[i, col] = s / Lb[i, 0]
        for i in range(H - 1, -1, -1):                  # L' x = y
            s = out[i, col]
            for j in range(i + 1, min(H, i + b + 1)):
                s -= Lb[j, j - i] * out[j, col]
            out[i, col] = s / Lb[i, 0]


@nb.njit(cache=True)
def _D1(p, out):
    H, d = p.shape
    for j in range(d):
        out[0, j] = p[0, j]
        for t in range(1, H):
            out[t, j] = p[t, j] - p[t - 1, j]


@nb.njit(cache=True)
def _D1T(y, out):
    H, d = y.shape
    for j in range(d):
        for t in range(H - 1):
            out[t, j] = y[t, j] - y[t + 1, j]
        out[H - 1, j] = y[H - 1, j]


@nb.njit(cache=True)
def _J(p, out):
    H, d = p.shape
    for j in range(d):
        for t in range(H):
            s = p[t, j]
            if t >= 1:
                s -= 3.0 * p[t - 1, j]
            if t >= 2:
                s += 3.0 * p[t - 2, j]
            if t >= 3:
                s -= p[t - 3, j]
            out[t, j] = s


@nb.njit(cache=True)
def _JT(y, out):
    H, d = y.shape
    for j in range(d):
        for t in range(H):
            s = y[t, j]
            if t + 1 < H:
                s -= 3.0 * y[t + 1, j]
            if t + 2 < H:
                s += 3.0 * y[t + 2, j]
            if t + 3 < H:
                s -= y[t + 3, j]
            out[t, j] = s


@nb.njit(cache=True)
def _project(x, radius, l2, out):
    H = x.shape[0]
    for t in range(H):
        for g in range(2):
            r = radius[t, g]
            c0 = 3 * g
            if l2:
                nrm = np.sqrt(x[t, c0] ** 2 + x[t, c0 + 1] ** 2 + x[t, c0 + 2] ** 2)
                sc = 1.0
                if nrm > r:
                    sc = r / nrm
                for j in range(3):
                    out[t, c0 + j] = x[t, c0 + j] * sc
            else:
                for j in range(3):
                    v = x[t, c0 + j]
                    out[t, c0 + j] = min(max(v, -r), r)


@nb.njit(cache=True)
def _assemble(P0b, D1b, Jb, r1, r2, r3):
    Kb = P0b + r2 * D1b + r3 * Jb
    for i in range(Kb.shape[0]):
        Kb[i, 0] += r1
    return Kb


@nb.njit(cache=True)
def admm_loop(P0b, D1b, Jb, q, m, c, radius, l2, vmax, use_box, mu, use_l1,
              rho, alpha, eps_abs, eps_rel, max_iter, adaptive, adapt_every,
              p, z1, z2, z3, u1, u2, u3):
    H, d = q.shape
    r1 = rho
    r2 = rho if use_box else 0.0
    r3 = rho if use_l1 else 0.0
    Lb = chol_band(_assemble(P0b, D1b, Jb, r1, r2, r3))
    nfact = 1
    rhs = np.empty((H, d)); tmp = np.empty((H, d)); tmp2 = np.empty((H, d))
    x = np.empty((H, d)); zn = np.empty((H, d)); dual = np.empty((H, d)); aty = np.empty((H, d))
    Dp = np.empty((H, d)); Jp = np.empty((H, d))
    n_con = H * d * (1 + int(use_box) + int(use_l1))
    converged = False
    k = 0
    for k in range(1, max_iter + 1):
        # ---- p-update: K p = -q + r1 (z1 + m - u1) + r2 D1'(z2 - u2) + r3 J'(z3 + c - u3)
        for t in range(H):
            for j in range(d):
                rhs[t, j] = -q[t, j] + r1 * (z1[t, j] + m[t, j] - u1[t, j])
        if use_box:
            _D1T(z2 - u2, tmp)
            rhs += r2 * tmp
        if use_l1:
            _JT(z3 + c - u3, tmp)
            rhs += r3 * tmp
        solve_band(Lb, rhs, p)

        prim = 0.0; nAp = 0.0; nz = 0.0; nb_ = 0.0
        # ---- block 1: trust region
        for t in range(H):
            for j in range(d):
                x[t, j] = alpha * (p[t, j] - m[t, j]) + (1 - alpha) * z1[t, j]
                tmp[t, j] = x[t, j] + u1[t, j]
        _project(tmp, radius, l2, zn)
        for t in range(H):
            for j in range(d):
                dual[t, j] = r1 * (zn[t, j] - z1[t, j])
                u1[t, j] += x[t, j] - zn[t, j]
                z1[t, j] = zn[t, j]
                e = p[t, j] - m[t, j] - z1[t, j]
                prim += e * e
                nAp += p[t, j] ** 2
                nz += z1[t, j] ** 2
                nb_ += m[t, j] ** 2
                aty[t, j] = r1 * u1[t, j]
        # ---- block 2: command limits
        if use_box:
            _D1(p, Dp)
            for t in range(H):
                for j in range(d):
                    x[t, j] = alpha * Dp[t, j] + (1 - alpha) * z2[t, j]
                    zz = min(max(x[t, j] + u2[t, j], -vmax), vmax)
                    tmp[t, j] = zz - z2[t, j]
                    u2[t, j] += x[t, j] - zz
                    z2[t, j] = zz
                    e = Dp[t, j] - zz
                    prim += e * e
                    nAp += Dp[t, j] ** 2
                    nz += zz * zz
            _D1T(tmp, tmp2)
            dual += r2 * tmp2
            _D1T(u2, tmp2)
            aty += r2 * tmp2
        # ---- block 3: l1 jerk
        if use_l1:
            _J(p, Jp)
            kap = mu / r3
            for t in range(H):
                for j in range(d):
                    a3 = Jp[t, j] - c[t, j]
                    x[t, j] = alpha * a3 + (1 - alpha) * z3[t, j]
                    v = x[t, j] + u3[t, j]
                    zz = np.sign(v) * max(abs(v) - kap, 0.0)
                    tmp[t, j] = zz - z3[t, j]
                    u3[t, j] += x[t, j] - zz
                    z3[t, j] = zz
                    e = a3 - zz
                    prim += e * e
                    nAp += Jp[t, j] ** 2
                    nz += zz * zz
                    nb_ += c[t, j] ** 2
            _JT(tmp, tmp2)
            dual += r3 * tmp2
            _JT(u3, tmp2)
            aty += r3 * tmp2

        r_prim = np.sqrt(prim)
        r_dual = np.sqrt(np.sum(dual * dual))
        naty = np.sqrt(np.sum(aty * aty))
        scale_p = np.sqrt(max(nAp, max(nz, nb_)))
        eps_pri = np.sqrt(n_con) * eps_abs + eps_rel * scale_p
        eps_dual = np.sqrt(H * d) * eps_abs + eps_rel * naty
        if r_prim <= eps_pri and r_dual <= eps_dual:
            converged = True
            break
        if adaptive and k % adapt_every == 0:
            num = r_prim / max(scale_p, 1e-12)
            den = r_dual / max(naty, 1e-12)
            ratio = np.sqrt(num / max(den, 1e-12))
            if ratio > 5.0 or ratio < 0.2:
                new_rho = min(max(rho * ratio, 1e-6), 1e6)
                s = rho / new_rho
                u1 *= s; u2 *= s; u3 *= s
                rho = new_rho
                r1 = rho
                r2 = rho if use_box else 0.0
                r3 = rho if use_l1 else 0.0
                Lb = chol_band(_assemble(P0b, D1b, Jb, r1, r2, r3))
                nfact += 1
    return k, converged, rho, nfact


class FastBandedADMM:
    """Drop-in replacement of BandedADMM (same CCFProblem/ADMMResult), compiled with Numba."""

    def __init__(self, settings: Optional[ADMMSettings] = None):
        self.s = settings or ADMMSettings()
        self._key = None
        self.n_factorizations = 0

    def _prepare(self, prob: CCFProblem):
        key = (prob.H, prob.w.tobytes(), float(prob.lam), float(prob.reg))
        if key != self._key:
            H = prob.H
            D1, J = first_difference(H), jerk_operator(H)
            P0 = D1.T @ np.diag(prob.w + prob.reg) @ D1 + prob.lam * (J.T @ J)
            ev = np.linalg.eigvalsh(P0)
            self._rho_auto = float(np.sqrt(max(ev[0], 1e-12) * ev[-1]))
            self._P0b, self._D1b, self._Jb = lower_band(P0), lower_band(D1.T @ D1), lower_band(J.T @ J)
            self._D1, self._J = D1, J
            self._key = key

    def solve(self, prob: CCFProblem, warm: Optional[dict] = None) -> ADMMResult:
        assert prob.d == 6 and [list(g) for g in prob.groups] == [[0, 1, 2], [3, 4, 5]]
        s = self.s
        t0 = time.perf_counter()
        self._prepare(prob)
        H, d = prob.H, prob.d
        D1, J = self._D1, self._J
        use_box, use_l1 = bool(np.isfinite(prob.vmax)), bool(prob.mu > 0)
        if warm is not None and "rho" in warm:
            rho = float(warm["rho"])
        else:
            rho = self._rho_auto if s.rho == "auto" else float(s.rho)
        q = -(D1.T @ (prob.w[:, None] * prob.rbar)) - prob.lam * (J.T @ prob.c)
        m = np.ascontiguousarray(prob.center, dtype=np.float64)
        if warm is not None:
            p = warm["p"].copy(); z1, z2, z3 = [z.copy() for z in warm["z"]]; u1, u2, u3 = [u.copy() for u in warm["u"]]
        else:
            p = m.copy()
            z1 = np.zeros((H, d))
            z2 = np.clip(D1 @ p, -prob.vmax, prob.vmax) if use_box else np.zeros((H, d))
            z3 = (J @ p - prob.c) if use_l1 else np.zeros((H, d))
            u1, u2, u3 = np.zeros((H, d)), np.zeros((H, d)), np.zeros((H, d))
        radius = np.ascontiguousarray(prob.radius, dtype=np.float64)
        vmax = float(prob.vmax) if use_box else 1e300
        k, conv, rho, nf = admm_loop(self._P0b, self._D1b, self._Jb, q, m, np.ascontiguousarray(prob.c),
                                     radius, prob.norm == "l2", vmax, use_box, float(prob.mu), use_l1,
                                     rho, s.alpha, s.eps_abs, s.eps_rel, s.max_iter, s.adaptive_rho,
                                     s.adapt_every, p, z1, z2, z3, u1, u2, u3)
        self.n_factorizations += nf
        r1, r2, r3 = rho, (rho if use_box else 0.0), (rho if use_l1 else 0.0)
        y = [r1 * u1, r2 * u2, r3 * u3]
        mult = np.zeros((H, 2))
        for g, cols in enumerate(prob.groups):
            yg = y[0][:, cols]
            mult[:, g] = np.linalg.norm(yg, axis=1) if prob.norm == "l2" else np.abs(yg).sum(axis=1)
        from .admm import BandedADMM
        res = ADMMResult(p=p, v=D1 @ p, z=[z1, z2, z3], y=y, iterations=int(k), converged=bool(conv),
                         objective=BandedADMM.objective(prob, p), solve_time=time.perf_counter() - t0,
                         n_factorizations=self.n_factorizations, tr_multipliers=mult)
        res.warm = {"p": p, "z": [z1, z2, z3], "u": [u1, u2, u3], "rho": rho}
        return res
