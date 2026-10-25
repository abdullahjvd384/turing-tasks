"""Reference estimator: log10 mean first-passage times of a force-clamped diffusion at unobserved forces.

Model (stated in the instruction): on [0, L] with reflecting ends, dq = [D(q)(F/kT - G'(q)) + D'(q)] dt +
sqrt(2 D(q)) dW; each frame reports the average of q over the frame plus Gaussian noise of standard deviation s.

Method
1. State space: a continuous-time Markov chain on M cells (Smoluchowski discretisation with detailed balance
   w.r.t. exp(-U), U = G - F q / kT), G a natural cubic spline (knots every 0.5 nm), log D a natural cubic spline
   (knots every 1.5 nm); the noise standard deviation s is the value given in setup.json.
2. Exposure average: by the Feynman-Kac formula, E_i[exp(iu * frame average) ; cell j at the frame end]
   = [exp(dt Q + iu X)]_ij (X = diag of cell positions); multiplying by the noise characteristic function
   exp(-s^2 u^2 / 2) and inverting the Fourier series on an FFT grid of y gives the exact transition-emission kernel
   K[i, j, y] of the frame. The tilted generator is similar to the complex-symmetric matrix dt S + iu X
   (S the symmetrised generator), which is diagonalised for every u.
3. Likelihood: forward-backward over the frames of every trace (equilibrium start at the trace's force).
   Gradient: Fisher identity (expected kernel use from forward-backward), adjoint of the Fourier inversion, and the
   Daleckii-Krein formula for the derivative of each matrix exponential.
4. Fit: L-BFGS with the exact kernel, first on a coarse grid (M = 24, a warm start), then on M = 48 cells.
5. Answer: the mean first-passage time of the fitted chain itself at the query force (linear solve on the cells
   below q_end, interpolated at q_start). The chain on 0.25 nm cells crosses barriers faster than the diffusion
   with the same G and D (by 0.02-0.03 in log10 for the landscapes of this family); the fit compensates in D, so
   the chain's own first-passage time is the consistent estimate, while the continuum formula applied to the
   fitted G and D would carry that offset.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

L = 12.0            # nm, the stated domain
NTHREADS = 2


# ----------------------------------------------------------------------------- forward-backward
@njit(cache=False)
def _one_trace(Kb, bidx, s0, n, pi0, Wloc, v0loc, alpha, c, beta, tmp):
    M = Kb.shape[1]
    for i in range(M):
        alpha[0, i] = pi0[i]
    ll = 0.0
    for k in range(1, n + 1):
        K = Kb[bidx[s0 + k - 1]]
        for j in range(M):
            tmp[j] = 0.0
        for i in range(M):
            ai = alpha[k - 1, i]
            for j in range(M):
                tmp[j] += ai * K[i, j]
        tot = 0.0
        for j in range(M):
            v = tmp[j]
            if v < 0.0:
                v = 0.0
            alpha[k, j] = v
            tot += v
        if tot <= 0.0:
            tot = 1e-300
        c[k] = tot
        inv = 1.0 / tot
        for j in range(M):
            alpha[k, j] *= inv
        ll += np.log(tot)
    for j in range(M):
        beta[j] = 1.0
    for k in range(n, 0, -1):
        b = bidx[s0 + k - 1]
        K = Kb[b]
        ick = 1.0 / c[k]
        Wb = Wloc[b]
        for i in range(M):
            ai = alpha[k - 1, i] * ick
            acc = 0.0
            for j in range(M):
                Wb[i, j] += ai * beta[j]
                acc += K[i, j] * beta[j]
            tmp[i] = acc * ick
        for i in range(M):
            beta[i] = tmp[i]
    for i in range(M):
        v0loc[i] += beta[i]
    return ll


@njit(parallel=True, cache=False)
def _fwd_bwd(Kb, bidx, starts, lens, pi0, W, v0, nthreads):
    """log-likelihood of every trace; W += dlogL/dKb, v0 += dlogL/dpi0."""
    M = Kb.shape[1]
    nt = starts.shape[0]
    nmax = 0
    for t in range(nt):
        if lens[t] > nmax:
            nmax = lens[t]
    Wl = np.zeros((nthreads,) + W.shape)
    vl = np.zeros((nthreads, M))
    lls = np.zeros(nthreads)
    for th in prange(nthreads):
        alpha = np.empty((nmax + 1, M))
        c = np.empty(nmax + 1)
        beta = np.empty(M)
        tmp = np.empty(M)
        for t in range(th, nt, nthreads):
            lls[th] += _one_trace(Kb, bidx, starts[t], lens[t], pi0, Wl[th], vl[th], alpha, c, beta, tmp)
    for th in range(nthreads):
        W += Wl[th]
        v0 += vl[th]
    return lls.sum()


# ----------------------------------------------------------------------------- model
def _spline_basis(knots, pts):
    B = np.empty((len(pts), len(knots)))
    for j in range(len(knots)):
        e = np.zeros(len(knots))
        e[j] = 1.0
        B[:, j] = CubicSpline(knots, e, bc_type="natural")(pts)
    return B


class Model:
    def __init__(self, groups, kT, dt, M=48, knot_G=0.5, knot_D=1.5, w=0.05, mode="exact"):
        """mode: "exact" (exposure-averaged kernel), "endpoint" (emission centred on the mean of the frame's two
        endpoint cells: warm start); the science controls also use "instant" (emission at the frame's end cell)
        and knot_D=None (one constant diffusivity)."""
        self.kT, self.dt, self.M, self.mode = kT, dt, M, mode
        self.h = L / M
        self.x = (np.arange(M) + 0.5) * self.h
        self.kG = np.linspace(0.0, L, int(round(L / knot_G)) + 1)
        self.kD = np.linspace(0.0, L, int(round(L / knot_D)) + 1) if knot_D else np.array([L / 2])
        self.BG = _spline_basis(self.kG, self.x)
        self.BD = _spline_basis(self.kD, np.arange(1, M) * self.h) if knot_D else np.ones((M - 1, 1))
        self.nG, self.nD = len(self.kG), len(self.kD)
        self.gfix = self.nG // 2
        self.DG = np.diff(np.eye(self.nG), 2, axis=0)
        self.DD = np.diff(np.eye(self.nD), 2, axis=0) if self.nD > 2 else np.zeros((0, self.nD))
        ymin = min(float(np.min(Y)) for _, Y in groups)
        ymax = max(float(np.max(Y)) for _, Y in groups)
        self.w = w
        # FFT window [y0, y0 + P): every observation and the support of every kernel (the exposure average lies
        # in [0, L]; the noise adds at most 6 s with negligible probability beyond) fit without wrap-around
        self.y0 = np.floor((min(ymin, 0.0) - 1.0) / w) * w
        span = max(ymax, L) + 1.0 - self.y0
        self.N = 2 * int(np.ceil(span / w / 2))                # FFT length (even); window P = N w
        self.P = self.N * w
        self.dat = []
        for F, Y in groups:
            b = np.rint((Y.ravel() - self.y0) / w).astype(np.int64)
            ub, inv = np.unique(b, return_inverse=True)
            n = Y.shape[1]
            self.dat.append(dict(F=F, ub=ub, yb=self.y0 + ub * w, bidx=inv.astype(np.int64),
                                 starts=np.arange(Y.shape[0], dtype=np.int64) * n,
                                 lens=np.full(Y.shape[0], n, np.int64)))

    def unpack(self, th):
        gG = np.insert(th[: self.nG - 1], self.gfix, 0.0)
        return gG, th[self.nG - 1: self.nG - 1 + self.nD], th[-1]

    def nll(self, th):
        gG, gD, ls = self.unpack(th)
        s = np.exp(ls)
        G = self.BG @ gG
        a = np.exp(self.BD @ gD) / self.h ** 2
        M, dt, X = self.M, self.dt, self.x
        total = 0.0
        dG = np.zeros(M)
        da = np.zeros(M - 1)
        dls = 0.0
        if self.mode == "exact":
            K = min(int(np.ceil(7.0 / max(s, 0.1) * self.P / (2 * np.pi))), self.N // 2 - 1)
            u = 2 * np.pi * np.arange(K + 1) / self.P
            gk = np.exp(-0.5 * s * s * u * u)
            shift = np.exp(-1j * u * self.y0)
        for d in self.dat:
            U = G - d["F"] / self.kT * X
            ep = np.exp(-(U[1:] - U[:-1]) / 2)
            em = 1.0 / ep
            diag = np.zeros(M)
            diag[:-1] -= a * ep
            diag[1:] -= a * em
            S = np.diag(diag) + np.diag(a, 1) + np.diag(a, -1)
            R = np.exp(0.5 * (U[:, None] - U[None, :]))
            pi0 = np.exp(-(U - U.min()))
            pi0 /= pi0.sum()
            if self.mode == "exact":
                Bk = dt * S[None, :, :] + 1j * u[:, None, None] * np.diag(X)[None, :, :]
                lam, V = np.linalg.eig(Bk)
                Vi = np.linalg.inv(V)
                E = np.matmul(V * np.exp(lam)[:, None, :], Vi)
                phi = gk[:, None, None] * E * R[None, :, :]
                c = np.zeros((self.N // 2 + 1, M, M), complex)
                c[: K + 1] = np.conj(phi * shift[:, None, None])
                Kb = np.ascontiguousarray((np.fft.irfft(c, n=self.N, axis=0) * (self.N / self.P))[d["ub"]])
            else:  # emission centred on the mean of the endpoint cells ("endpoint") or on the end cell ("instant")
                lam_s, Vs = np.linalg.eigh(S)
                Pm = (Vs * np.exp(dt * lam_s)) @ Vs.T * R
                mid = 0.5 * (X[:, None] + X[None, :]) if self.mode == "endpoint" else np.broadcast_to(X[None, :], (M, M))
                em_ = np.exp(-0.5 * ((d["yb"][:, None, None] - mid[None]) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
                Kb = np.ascontiguousarray(Pm[None, :, :] * em_)
            W = np.zeros_like(Kb)
            v0 = np.zeros(M)
            total += _fwd_bwd(Kb, d["bidx"], d["starts"], d["lens"], pi0, W, v0, NTHREADS)
            if self.mode == "exact":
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
                ViT = np.swapaxes(Vi, 1, 2)
                VT = np.swapaxes(V, 1, 2)
                H = np.matmul(np.matmul(VT, Zt), ViT) * Phi
                Gam = np.real(np.matmul(np.matmul(ViT, H), VT)).sum(axis=0)
            else:
                WP = np.einsum("bij,bij->ij", W, em_)
                z = (d["yb"][:, None, None] - mid[None]) / s
                dls += np.einsum("bij,bij->", W * Pm[None, :, :], em_ * (z * z - 1) / s)
                Y = WP * Pm
                dU = 0.5 * (Y.sum(axis=1) - Y.sum(axis=0))
                el = np.exp(dt * lam_s)
                dl = dt * (lam_s[:, None] - lam_s[None, :])
                with np.errstate(divide="ignore", invalid="ignore"):
                    Phi = (el[:, None] - el[None, :]) / dl
                small = np.abs(dl) < 1e-10
                if small.any():
                    Phi = np.where(small, np.exp(0.5 * dt * (lam_s[:, None] + lam_s[None, :])), Phi)
                Gam = Vs @ ((Vs.T @ (WP * R) @ Vs) * Phi) @ Vs.T
            gd = np.diag(Gam)
            go = np.diag(Gam, 1) + np.diag(Gam, -1)
            dU[:-1] += dt * gd[:-1] * (-a * ep / 2)
            dU[1:] += dt * gd[1:] * (-a * em / 2)
            dU[1:] += dt * gd[:-1] * (a * ep / 2)
            dU[:-1] += dt * gd[1:] * (a * em / 2)
            da += dt * (go - gd[:-1] * ep - gd[1:] * em)
            dU += -pi0 * v0 + pi0 * np.sum(pi0 * v0)
            dG += dU
        d2G = self.DG @ gG
        d2D = self.DD @ gD
        val = -total + np.sum(d2G ** 2) + np.sum(d2D ** 2)
        ggG = -(self.BG.T @ dG) + 2 * self.DG.T @ d2G
        ggD = -(self.BD.T @ (da * a)) + 2 * self.DD.T @ d2D
        return val, np.concatenate([np.delete(ggG, self.gfix), ggD, [-dls * s]])

    def functions(self, th):
        gG, gD, _ = self.unpack(th)
        Gs = CubicSpline(self.kG, gG, bc_type="natural")
        if self.nD == 1:
            return Gs, (lambda q: np.exp(gD[0]) * np.ones_like(np.asarray(q, float)))
        Ds = CubicSpline(self.kD, gD, bc_type="natural")
        return Gs, (lambda q: np.exp(Ds(q)))


def initial_theta(model, groups, kT, s):
    """Free energy from the pooled histograms (Boltzmann inversion, force removed), D = 0.5, the given s."""
    edges = np.linspace(0.0, L, 49)
    xc = 0.5 * (edges[1:] + edges[:-1])
    acc = np.zeros(len(xc))
    for F, Y in groups:
        hist, _ = np.histogram(np.clip(Y.ravel(), 1e-6, L - 1e-6), edges, density=True)
        g = -np.log(np.maximum(hist, 1e-4)) + F / kT * xc
        acc += g - np.interp(L / 2, xc, g)
    gG = np.interp(model.kG, xc, acc / len(groups))
    gG -= gG[model.gfix]
    return np.concatenate([np.delete(gG, model.gfix), np.full(model.nD, np.log(0.5)), [np.log(s)]])


def chain_mfpt(model, th, F, qs, qe):
    """Mean first-passage time (ms) of the fitted chain at force F from q_start to q_end: cells with centre below
    q_end are transient, the rest absorbing; T solves Q_TT T = -1, interpolated linearly at q_start."""
    gG, gD, _ = model.unpack(th)
    U = model.BG @ gG - F / model.kT * model.x
    a = np.exp(model.BD @ gD) / model.h ** 2
    dU = U[1:] - U[:-1]
    up, dn = a * np.exp(-dU / 2), a * np.exp(dU / 2)
    M = model.M
    Q = np.zeros((M, M))
    i = np.arange(M - 1)
    Q[i, i + 1] = up
    Q[i + 1, i] = dn
    Q[i, i] -= up
    Q[i + 1, i + 1] -= dn
    ne = int(np.sum(model.x < qe))
    T = np.linalg.solve(Q[:ne, :ne], -np.ones(ne))
    return float(np.interp(qs, model.x[:ne], T))


def fit(model, th0, maxiter, ftol):
    """L-BFGS-B; the last parameter (log s) is held at its given value."""
    bounds = [(None, None)] * (len(th0) - 1) + [(th0[-1], th0[-1])]
    r = minimize(model.nll, th0, jac=True, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=maxiter, maxcor=20, ftol=ftol))
    return r.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    set_num_threads(NTHREADS)
    t0 = time.time()
    setup = json.load(open(os.path.join(args.data_dir, "setup.json")))
    query = json.load(open(os.path.join(args.data_dir, "query.json")))
    frames = pd.read_csv(os.path.join(args.data_dir, "frames.csv"))
    kT = float(setup["kT_pN_nm"])
    dt = float(setup["frame_interval_ms"])
    force_of = {int(k): float(v) for k, v in setup["trace_force_pN"].items()}
    frames = frames.sort_values(["trace", "frame"])
    groups = {}
    for tr, sub in frames.groupby("trace"):
        groups.setdefault(force_of[int(tr)], []).append(sub["position_nm"].to_numpy(float))
    grouped = []
    for F in sorted(groups):
        n = min(len(y) for y in groups[F])
        grouped.append((F, np.array([y[:n] for y in groups[F]])))
    coarse = Model(grouped, kT, dt, M=24, mode="exact")           # warm start (same parameters, coarser grid)
    th = fit(coarse, initial_theta(coarse, grouped, kT, float(setup["noise_sd_nm"])), 400, 1e-9)
    exact = Model(grouped, kT, dt, M=48, mode="exact")
    th = fit(exact, th, 400, 1e-10)
    out = {f"log10_mfpt_{k + 1}": float(np.log10(chain_mfpt(exact, th, F, query["q_start_nm"], query["q_end_nm"])))
           for k, F in enumerate(query["forces_pN"])}
    with open(args.output, "w") as fh:
        json.dump(out, fh)
    print(f"done in {time.time() - t0:.0f} s: {out}", flush=True)


if __name__ == "__main__":
    main()
