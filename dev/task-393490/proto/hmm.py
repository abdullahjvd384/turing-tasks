"""Prototype reference likelihood.

State: CTMC on M cells of [0, L] (Smoluchowski discretisation, detailed balance w.r.t. exp(-U)).
Observation of frame k: average of the cell position over the frame + N(0, s^2).
Kernel K[i, j, y] = P(cell j at frame end, observation in dy | cell i at frame start)
                  = (1/2pi) int exp(-iuy - s^2 u^2 / 2) [exp(dt Q + iu X)]_ij du   (Feynman-Kac),
evaluated on an FFT grid of y; the forward algorithm uses the binned observations.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline

KT = 4.11


def spline_basis(knots, pts):
    n = len(knots)
    B = np.empty((len(pts), n))
    for j in range(n):
        e = np.zeros(n); e[j] = 1.0
        B[:, j] = CubicSpline(knots, e, bc_type="natural")(pts)
    return B


@njit(cache=False)
def fwd_bwd(Kb, bidx, starts, lens, pi0, W, v0):
    """Kb: (nb, M, M) kernels; bidx: compact bin index per frame; traces given by starts/lens.
    Accumulates W[b] += dlogL/dKb[b]; v0 += dlogL/dpi0 (per trace). Returns logL."""
    M = Kb.shape[1]
    ll = 0.0
    nmax = 0
    for t in range(starts.shape[0]):
        if lens[t] > nmax:
            nmax = lens[t]
    alpha = np.empty((nmax + 1, M))
    c = np.empty(nmax + 1)
    beta = np.empty(M)
    tmp = np.empty(M)
    for t in range(starts.shape[0]):
        s0 = starts[t]; n = lens[t]
        for i in range(M):
            alpha[0, i] = pi0[i]
        for k in range(1, n + 1):
            K = Kb[bidx[s0 + k - 1]]
            tot = 0.0
            for j in range(M):
                acc = 0.0
                for i in range(M):
                    acc += alpha[k - 1, i] * K[i, j]
                if acc < 0.0:
                    acc = 0.0
                alpha[k, j] = acc
                tot += acc
            if tot <= 0.0:
                tot = 1e-300
            c[k] = tot
            for j in range(M):
                alpha[k, j] /= tot
            ll += np.log(tot)
        for j in range(M):
            beta[j] = 1.0
        for k in range(n, 0, -1):
            b = bidx[s0 + k - 1]
            K = Kb[b]
            ck = c[k]
            Wb = W[b]
            for i in range(M):
                ai = alpha[k - 1, i] / ck
                if ai != 0.0:
                    for j in range(M):
                        Wb[i, j] += ai * beta[j]
            for i in range(M):
                acc = 0.0
                for j in range(M):
                    acc += K[i, j] * beta[j]
                tmp[i] = acc / ck
            for i in range(M):
                beta[i] = tmp[i]
        for i in range(M):
            v0[i] += beta[i]  # dlogL/dpi0_i = beta_0(i) (alpha_0 = pi0, unnormalised scaling c0 = 1)
    return ll


def _phi_matrix(lam):
    """Divided differences of exp at eigenvalues lam."""
    el = np.exp(lam)
    d = lam[:, None] - lam[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        Phi = (el[:, None] - el[None, :]) / d
    small = np.abs(d) < 1e-8
    if small.any():
        mid = np.exp(0.5 * (lam[:, None] + lam[None, :]))
        Phi = np.where(small, mid * (1 + d * d / 24.0), Phi)
    return Phi


class Model:
    def __init__(self, L=12.0, M=60, nG=25, nD=9, dt=1.0, w=0.05, N=512, y0=None, smin=0.3):
        self.L, self.M, self.dt = L, M, dt
        self.h = L / M
        self.x = (np.arange(M) + 0.5) * self.h
        self.xh = (np.arange(1, M)) * self.h
        self.kG = np.linspace(0, L, nG)
        self.kD = np.linspace(0, L, nD)
        self.BG = spline_basis(self.kG, self.x)
        self.BD = spline_basis(self.kD, self.xh)
        self.nG, self.nD = nG, nD
        self.gfix = nG // 2
        self.w, self.N = w, N
        self.P = w * N
        self.y0 = -0.5 * (self.P - L) if y0 is None else y0
        self.smin = smin

    # ---- parameters ----
    def unpack(self, th):
        gG = np.insert(th[: self.nG - 1], self.gfix, 0.0)
        gD = th[self.nG - 1: self.nG - 1 + self.nD]
        ls = th[-1]
        return gG, gD, ls

    def n_par(self):
        return self.nG - 1 + self.nD + 1

    # ---- data ----
    def set_data(self, forces, traces):
        """traces: list (per force) of 2-D arrays (ntrace, nframes)."""
        self.forces = list(forces)
        self.dat = []
        for F, Y in zip(forces, traces):
            Y = np.atleast_2d(np.asarray(Y, float))
            b = np.rint((Y.ravel() - self.y0) / self.w).astype(np.int64)
            if b.min() < 0 or b.max() >= self.N:
                raise ValueError("observation outside the FFT window")
            ub, inv = np.unique(b, return_inverse=True)
            lens = np.full(Y.shape[0], Y.shape[1], np.int64)
            starts = np.arange(Y.shape[0], dtype=np.int64) * Y.shape[1]
            self.dat.append(dict(F=F, ub=ub, bidx=inv.astype(np.int64), starts=starts, lens=lens))

    # ---- likelihood and gradient ----
    def nll(self, th, grad=True, pen=(1.0, 1.0)):
        gG, gD, ls = self.unpack(th)
        s = np.exp(ls)
        G = self.BG @ gG
        Dh = np.exp(self.BD @ gD)
        a = Dh / self.h ** 2
        M, dt = self.M, self.dt
        X = self.x
        K = int(np.ceil(7.0 / max(s, self.smin) * self.P / (2 * np.pi)))
        K = min(K, self.N // 2 - 1)
        u = 2 * np.pi * np.arange(K + 1) / self.P
        gk = np.exp(-0.5 * s * s * u * u)
        shift = np.exp(-1j * u * self.y0)
        total = 0.0
        dG = np.zeros(M)
        da = np.zeros(M - 1)
        dls = 0.0
        for d in self.dat:
            f = d["F"] / KT
            U = G - f * X
            ep = np.exp(-(U[1:] - U[:-1]) / 2)
            em = 1.0 / ep
            diag = np.zeros(M)
            diag[:-1] -= a * ep
            diag[1:] -= a * em
            S = np.diag(diag) + np.diag(a, 1) + np.diag(a, -1)
            R = np.exp(0.5 * (U[:, None] - U[None, :]))
            pi0 = np.exp(-(U - U.min())); pi0 /= pi0.sum()
            # eigen-decompositions (batched over u)
            Bk = dt * S[None, :, :] + 1j * u[:, None, None] * np.diag(X)[None, :, :]
            lam, V = np.linalg.eig(Bk)
            Vi = np.linalg.inv(V)
            E = np.matmul(V * np.exp(lam)[:, None, :], Vi)
            phi = gk[:, None, None] * E * R[None, :, :]
            # kernel on FFT grid
            a_k = phi * shift[:, None, None]
            c = np.zeros((self.N // 2 + 1, M, M), complex)
            c[: K + 1] = np.conj(a_k)
            pk = np.fft.irfft(c, n=self.N, axis=0) * (self.N / self.P)  # (N, M, M)
            Kb = np.ascontiguousarray(pk[d["ub"]])
            W = np.zeros_like(Kb)
            v0 = np.zeros(M)
            ll = fwd_bwd(Kb, d["bidx"], d["starts"], d["lens"], pi0, W, v0)
            total += ll
            if not grad:
                continue
            # adjoint through the FFT
            Wf = np.zeros((self.N, M, M))
            Wf[d["ub"]] = W
            Zh = np.fft.fft(Wf, axis=0)[: K + 1] * (2.0 / self.P)
            Zh[0] *= 0.5
            Z = Zh * shift[:, None, None]
            Y = np.real(np.sum(Z * phi, axis=0))
            dls += np.sum(np.real(np.sum(Z * phi, axis=(1, 2))) * (-s * u * u))
            dU = 0.5 * (Y.sum(axis=1) - Y.sum(axis=0))
            Zt = Z * gk[:, None, None] * R[None, :, :]
            el = np.exp(lam)
            dl = lam[:, :, None] - lam[:, None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                Phi = (el[:, :, None] - el[:, None, :]) / dl
            small = np.abs(dl) < 1e-8
            if small.any():
                mid = np.exp(0.5 * (lam[:, :, None] + lam[:, None, :]))
                Phi = np.where(small, mid, Phi)
            ViT = np.swapaxes(Vi, 1, 2)
            VT = np.swapaxes(V, 1, 2)
            H = np.matmul(np.matmul(VT, Zt), ViT) * Phi
            Gam = np.real(np.matmul(np.matmul(ViT, H), VT)).sum(axis=0)
            gd = np.diag(Gam)
            go = np.diag(Gam, 1) + np.diag(Gam, -1)
            # dS -> dU, da
            dU[:-1] += dt * gd[:-1] * (-a * ep / 2)
            dU[1:] += dt * gd[1:] * (-a * em / 2)
            dU[1:] += dt * gd[:-1] * (a * ep / 2)
            dU[:-1] += dt * gd[1:] * (a * em / 2)
            da += dt * (go - gd[:-1] * ep - gd[1:] * em)
            # start distribution
            dU += -pi0 * v0 + pi0 * np.sum(pi0 * v0)
            dG += dU
        # penalties (second differences of knot values)
        lamG, lamD = pen
        d2G = np.diff(gG, 2); d2D = np.diff(gD, 2)
        val = -total + lamG * np.sum(d2G ** 2) + lamD * np.sum(d2D ** 2)
        if not grad:
            return val
        ggG = -(self.BG.T @ dG)
        ggD = -(self.BD.T @ (da * a))
        # penalty grads
        DG = np.diff(np.eye(self.nG), 2, axis=0); DD = np.diff(np.eye(self.nD), 2, axis=0)
        ggG += 2 * lamG * DG.T @ d2G
        ggD += 2 * lamD * DD.T @ d2D
        g = np.concatenate([np.delete(ggG, self.gfix), ggD, [-dls * s]])
        return val, g

    # ---- functions for prediction ----
    def functions(self, th):
        gG, gD, ls = self.unpack(th)
        Gs = CubicSpline(self.kG, gG, bc_type="natural")
        Ds = CubicSpline(self.kD, gD, bc_type="natural")
        return (lambda q: Gs(q)), (lambda q: np.exp(Ds(q))), np.exp(ls)
