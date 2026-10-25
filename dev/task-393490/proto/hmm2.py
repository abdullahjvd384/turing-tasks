"""Prototype reference likelihood v2 (speed-ups + switches for shortcut variants).

blur=True : frame observation = exposure average over the frame + N(0, s^2)  (Feynman-Kac kernel)
blur=False: frame observation = position at the end of the frame + N(0, s^2)  (shortcut)
nD=1      : constant diffusivity (shortcut)
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.interpolate import CubicSpline
from fb_fast import fwd_bwd_par

KT = 4.11


def spline_basis(knots, pts):
    n = len(knots)
    if n == 1:
        return np.ones((len(pts), 1))
    B = np.empty((len(pts), n))
    for j in range(n):
        e = np.zeros(n); e[j] = 1.0
        B[:, j] = CubicSpline(knots, e, bc_type="natural")(pts)
    return B


class Model:
    def __init__(self, L=12.0, M=60, nG=25, nD=9, dt=1.0, w=0.05, N=400, y0=-4.0, smin=0.25,
                 blur=True, nthreads=2, pen=(1.0, 1.0), trap=False):
        self.L, self.M, self.dt = L, M, dt
        self.h = L / M
        self.x = (np.arange(M) + 0.5) * self.h
        self.xh = np.arange(1, M) * self.h
        self.kG = np.linspace(0, L, nG)
        self.kD = np.linspace(0, L, nD) if nD > 1 else np.array([L / 2])
        self.BG = spline_basis(self.kG, self.x)
        self.BD = spline_basis(self.kD, self.xh)
        self.nG, self.nD = nG, nD
        self.gfix = nG // 2
        self.w, self.N = w, N
        self.P = w * N
        self.y0 = y0
        self.smin = smin
        self.blur = blur
        self.trap = trap
        self.nthreads = nthreads
        self.pen = pen
        self.DG = np.diff(np.eye(nG), 2, axis=0)
        self.DD = np.diff(np.eye(nD), 2, axis=0) if nD > 2 else np.zeros((0, nD))

    def unpack(self, th):
        gG = np.insert(th[: self.nG - 1], self.gfix, 0.0)
        gD = th[self.nG - 1: self.nG - 1 + self.nD]
        return gG, gD, th[-1]

    def n_par(self):
        return self.nG - 1 + self.nD + 1

    def set_data(self, forces, traces):
        self.dat = []
        for F, Y in zip(forces, traces):
            Y = np.atleast_2d(np.asarray(Y, float))
            b = np.rint((Y.ravel() - self.y0) / self.w).astype(np.int64)
            if b.min() < 0 or b.max() >= self.N:
                raise ValueError("observation outside the FFT window")
            ub, inv = np.unique(b, return_inverse=True)
            lens = np.full(Y.shape[0], Y.shape[1], np.int64)
            starts = np.arange(Y.shape[0], dtype=np.int64) * Y.shape[1]
            self.dat.append(dict(F=F, ub=ub, yb=self.y0 + ub * self.w, bidx=inv.astype(np.int64),
                                 starts=starts, lens=lens))

    def _S(self, U, a):
        M = self.M
        ep = np.exp(-(U[1:] - U[:-1]) / 2)
        em = 1.0 / ep
        diag = np.zeros(M)
        diag[:-1] -= a * ep
        diag[1:] -= a * em
        S = np.diag(diag) + np.diag(a, 1) + np.diag(a, -1)
        return S, ep, em

    def nll(self, th, grad=True):
        gG, gD, ls = self.unpack(th)
        s = np.exp(ls)
        G = self.BG @ gG
        a = np.exp(self.BD @ gD) / self.h ** 2
        M, dt, X = self.M, self.dt, self.x
        total = 0.0
        dG = np.zeros(M); da = np.zeros(M - 1); dls = 0.0
        if self.blur:
            K = int(np.ceil(7.0 / max(s, self.smin) * self.P / (2 * np.pi)))
            K = min(K, self.N // 2 - 1)
            u = 2 * np.pi * np.arange(K + 1) / self.P
            gk = np.exp(-0.5 * s * s * u * u)
            shift = np.exp(-1j * u * self.y0)
        for d in self.dat:
            U = G - d["F"] / KT * X
            S, ep, em = self._S(U, a)
            R = np.exp(0.5 * (U[:, None] - U[None, :]))
            pi0 = np.exp(-(U - U.min())); pi0 /= pi0.sum()
            if self.blur:
                Bk = dt * S[None, :, :] + 1j * u[:, None, None] * np.diag(X)[None, :, :]
                lam, V = np.linalg.eig(Bk)
                Vi = np.linalg.inv(V)
                E = np.matmul(V * np.exp(lam)[:, None, :], Vi)
                phi = gk[:, None, None] * E * R[None, :, :]
                c = np.zeros((self.N // 2 + 1, M, M), complex)
                c[: K + 1] = np.conj(phi * shift[:, None, None])
                pk = np.fft.irfft(c, n=self.N, axis=0) * (self.N / self.P)
                Kb = np.ascontiguousarray(pk[d["ub"]])
            else:
                lam, Vs = np.linalg.eigh(S)
                P = (Vs * np.exp(dt * lam)) @ Vs.T * R  # transition matrix
                if self.trap:   # emission centred on the mean of the two endpoint positions
                    mid = 0.5 * (X[:, None] + X[None, :])
                    em_ = np.exp(-0.5 * ((d["yb"][:, None, None] - mid[None]) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
                    Kb = np.ascontiguousarray(P[None, :, :] * em_)
                else:
                    em_ = np.exp(-0.5 * ((d["yb"][:, None] - X[None, :]) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
                    Kb = np.ascontiguousarray(P[None, :, :] * em_[:, None, :])
            W = np.zeros_like(Kb)
            v0 = np.zeros(M)
            total += fwd_bwd_par(Kb, d["bidx"], d["starts"], d["lens"], pi0, W, v0, self.nthreads)
            if not grad:
                continue
            if self.blur:
                Wf = np.zeros((self.N, M, M))
                Wf[d["ub"]] = W
                Zh = np.fft.fft(Wf, axis=0)[: K + 1] * (2.0 / self.P)
                Zh[0] *= 0.5
                Z = Zh * shift[:, None, None]
                ZP = Z * phi
                Y = np.real(ZP.sum(axis=0))
                dls += np.sum(np.real(ZP.sum(axis=(1, 2))) * (-s * u * u))
                dU = 0.5 * (Y.sum(axis=1) - Y.sum(axis=0))
                Zt = Z * gk[:, None, None] * R[None, :, :]
                el = np.exp(lam)
                dl = lam[:, :, None] - lam[:, None, :]
                with np.errstate(divide="ignore", invalid="ignore"):
                    Phi = (el[:, :, None] - el[:, None, :]) / dl
                small = np.abs(dl) < 1e-10
                if small.any():
                    Phi = np.where(small, np.exp(0.5 * (lam[:, :, None] + lam[:, None, :])), Phi)
                ViT = np.swapaxes(Vi, 1, 2); VT = np.swapaxes(V, 1, 2)
                H = np.matmul(np.matmul(VT, Zt), ViT) * Phi
                Gam = np.real(np.matmul(np.matmul(ViT, H), VT)).sum(axis=0)
            else:
                # K[b,i,j] = P_ij * e_b(j);  P = R * E, E = exp(dt S) (real symmetric)
                if self.trap:
                    WP = np.einsum("bij,bij->ij", W, em_)
                    z = (d["yb"][:, None, None] - mid[None]) / s
                    dls_b = np.einsum("bij,bij->", W * P[None, :, :], em_ * (z * z - 1) / s)
                else:
                    WP = np.einsum("bij,bj->ij", W, em_)          # dlogL/dP
                    z = (d["yb"][:, None] - X[None, :]) / s
                    dls_b = np.einsum("bij,bij->", W * P[None, :, :], (em_ * (z * z - 1) / s)[:, None, :])
                dls += dls_b
                Y = WP * P
                dU = 0.5 * (Y.sum(axis=1) - Y.sum(axis=0))
                Zt = WP * R
                el = np.exp(dt * lam)
                dl = dt * (lam[:, None] - lam[None, :])
                with np.errstate(divide="ignore", invalid="ignore"):
                    Phi = (el[:, None] - el[None, :]) / dl
                small = np.abs(dl) < 1e-10
                if small.any():
                    Phi = np.where(small, np.exp(0.5 * dt * (lam[:, None] + lam[None, :])), Phi)
                H = (Vs.T @ Zt @ Vs) * Phi
                Gam = Vs @ H @ Vs.T
            gd = np.diag(Gam)
            go = np.diag(Gam, 1) + np.diag(Gam, -1)
            dU[:-1] += dt * gd[:-1] * (-a * ep / 2)
            dU[1:] += dt * gd[1:] * (-a * em / 2)
            dU[1:] += dt * gd[:-1] * (a * ep / 2)
            dU[:-1] += dt * gd[1:] * (a * em / 2)
            da += dt * (go - gd[:-1] * ep - gd[1:] * em)
            dU += -pi0 * v0 + pi0 * np.sum(pi0 * v0)
            dG += dU
        lamG, lamD = self.pen
        d2G = self.DG @ gG; d2D = self.DD @ gD
        val = -total + lamG * np.sum(d2G ** 2) + lamD * np.sum(d2D ** 2)
        if not grad:
            return val
        ggG = -(self.BG.T @ dG) + 2 * lamG * self.DG.T @ d2G
        ggD = -(self.BD.T @ (da * a)) + 2 * lamD * self.DD.T @ d2D
        return val, np.concatenate([np.delete(ggG, self.gfix), ggD, [-dls * s]])

    def functions(self, th):
        gG, gD, ls = self.unpack(th)
        Gs = CubicSpline(self.kG, gG, bc_type="natural")
        if self.nD == 1:
            Dfun = lambda q: np.exp(gD[0]) * np.ones_like(np.asarray(q, float))
        else:
            Ds = CubicSpline(self.kD, gD, bc_type="natural")
            Dfun = lambda q: np.exp(Ds(q))
        return (lambda q: Gs(q)), Dfun, np.exp(ls)
