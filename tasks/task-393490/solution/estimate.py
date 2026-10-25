"""Reference estimator: log10 mean first-passage times of a force-clamped diffusion with dynamic disorder at
unrecorded forces.

Model (stated in the instruction): on [0, L] with reflecting ends, dq = a(t) [D(q)(F/kT - G'(q)) + D'(q)] dt +
sqrt(2 a(t) D(q)) dW, where a(t) is an unrecorded stationary two-state Markov jump process with values 1 and lam
(rates k12: 1 -> lam, k21: lam -> 1), not influenced by q or by the force; each frame reports the average of q over
the frame plus Gaussian noise of the given standard deviation s.

Method
1. State space: (substate, cell). Within a substate the extension is a continuous-time Markov chain on M cells
   (Smoluchowski discretisation with detailed balance w.r.t. exp(-U), U = G - F q / kT); G a natural cubic spline
   (knots every 0.5 nm), log D a natural cubic spline (knots every 1.5 nm); in substate 2 every rate is lam times
   larger. The substate is held during a frame and switches between frames with the exact two-state transition
   matrix over one frame (a switch inside a frame, probability frame / holding time, is attributed to the frame's
   end).
2. Exposure average: for each substate, by the Feynman-Kac formula E_i[exp(iu * frame average); cell j at the
   frame end] = [exp(dt Q + iu X)]_ij; multiplying by the noise characteristic function exp(-s^2 u^2 / 2) and
   inverting the Fourier series on an FFT grid of y gives the exact transition-emission kernel of the frame. The
   tilted generator is similar to the complex-symmetric matrix dt S + iu X (S the symmetrised generator), which is
   diagonalised for every u.
3. Likelihood: forward-backward over the frames of every trace on the 2 M states (equilibrium position and
   stationary substate at the start). Gradient: Fisher identity, adjoint of the Fourier inversion, Daleckii-Krein
   derivative of each exponential, and the derivatives of the two-state transition matrix and stationary law.
4. Fit: L-BFGS, first on a coarse grid (M = 24, a warm start), then on M = 48 cells.
5. Answer: the mean first-passage time of the fitted augmented chain at the query force (linear solve on the cells
   below q_end in both substates, stationary substate at the start, interpolated at q_start). The chain on 0.25 nm
   cells crosses barriers faster than the diffusion with the same G and D; the fit compensates in D, so the chain's
   own first-passage time is the consistent estimate.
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


# ----------------------------------------------------------------------------- forward-backward (2 substates)
@njit(cache=False)
def _one_trace(K0, K1, P, bidx, s0, n, a0, W0, W1, dP, v0, alpha, tmp, c, beta, gb, nb):
    M = K0.shape[1]
    for z in range(2):
        for i in range(M):
            alpha[0, z, i] = a0[z, i]
    ll = 0.0
    for k in range(1, n + 1):
        b = bidx[s0 + k - 1]
        for z in range(2):
            K = K0[b] if z == 0 else K1[b]
            for j in range(M):
                tmp[k, z, j] = 0.0
            for i in range(M):
                ai = alpha[k - 1, z, i]
                if ai != 0.0:
                    for j in range(M):
                        tmp[k, z, j] += ai * K[i, j]
        tot = 0.0
        for z2 in range(2):
            for j in range(M):
                v = P[0, z2] * tmp[k, 0, j] + P[1, z2] * tmp[k, 1, j]
                if v < 0.0:
                    v = 0.0
                alpha[k, z2, j] = v
                tot += v
        if tot <= 0.0:
            tot = 1e-300
        c[k] = tot
        inv = 1.0 / tot
        for z2 in range(2):
            for j in range(M):
                alpha[k, z2, j] *= inv
        ll += np.log(tot)
    for z in range(2):
        for j in range(M):
            beta[z, j] = 1.0
    for k in range(n, 0, -1):
        b = bidx[s0 + k - 1]
        ick = 1.0 / c[k]
        for z in range(2):
            for z2 in range(2):
                acc = 0.0
                for j in range(M):
                    acc += tmp[k, z, j] * beta[z2, j]
                dP[z, z2] += acc * ick
            for j in range(M):
                gb[z, j] = P[z, 0] * beta[0, j] + P[z, 1] * beta[1, j]
        for z in range(2):
            K = K0[b] if z == 0 else K1[b]
            Wb = W0[b] if z == 0 else W1[b]
            for i in range(M):
                ai = alpha[k - 1, z, i] * ick
                acc = 0.0
                for j in range(M):
                    Wb[i, j] += ai * gb[z, j]
                    acc += K[i, j] * gb[z, j]
                nb[z, i] = acc * ick
        for z in range(2):
            for i in range(M):
                beta[z, i] = nb[z, i]
    for z in range(2):
        for i in range(M):
            v0[z, i] += beta[z, i]
    return ll


@njit(parallel=True, cache=False)
def _fwd_bwd(K0, K1, P, bidx, starts, lens, a0, W0, W1, dP, v0, nthreads):
    """log-likelihood of every trace; W0/W1 += dlogL/dK0/dK1, dP += dlogL/dP, v0 += dlogL/d(initial alpha)."""
    M = K0.shape[1]
    nt = starts.shape[0]
    nmax = 0
    for t in range(nt):
        if lens[t] > nmax:
            nmax = lens[t]
    W0l = np.zeros((nthreads,) + W0.shape)
    W1l = np.zeros((nthreads,) + W1.shape)
    dPl = np.zeros((nthreads, 2, 2))
    vl = np.zeros((nthreads, 2, M))
    lls = np.zeros(nthreads)
    for th in prange(nthreads):
        alpha = np.empty((nmax + 1, 2, M))
        tmp = np.empty((nmax + 1, 2, M))
        c = np.empty(nmax + 1)
        beta = np.empty((2, M))
        gb = np.empty((2, M))
        nb = np.empty((2, M))
        for t in range(th, nt, nthreads):
            lls[th] += _one_trace(K0, K1, P, bidx, starts[t], lens[t], a0, W0l[th], W1l[th], dPl[th], vl[th],
                                  alpha, tmp, c, beta, gb, nb)
    for th in range(nthreads):
        W0 += W0l[th]
        W1 += W1l[th]
        dP += dPl[th]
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


def switch_matrix(k12, k21, dt):
    """Two-state transition matrix over dt and the stationary law (substate 1 has value 1, substate 2 lam)."""
    K = k12 + k21
    e = np.exp(-K * dt)
    P = np.array([[k21 + k12 * e, k12 * (1 - e)], [k21 * (1 - e), k12 + k21 * e]]) / K
    return P, np.array([k21, k12]) / K


class Model:
    def __init__(self, groups, kT, dt, M=48, knot_G=0.5, knot_D=1.5, w=0.05, mode="exact"):
        """mode: "exact" (exposure-averaged kernel); the science controls also use "instant" (emission at the
        frame's end cell)."""
        self.kT, self.dt, self.M, self.mode = kT, dt, M, mode
        self.h = L / M
        self.x = (np.arange(M) + 0.5) * self.h
        self.kG = np.linspace(0.0, L, int(round(L / knot_G)) + 1)
        self.kD = np.linspace(0.0, L, int(round(L / knot_D)) + 1)
        self.BG = _spline_basis(self.kG, self.x)
        self.BD = _spline_basis(self.kD, np.arange(1, M) * self.h)
        self.nG, self.nD = len(self.kG), len(self.kD)
        self.gfix = self.nG // 2
        self.DG = np.diff(np.eye(self.nG), 2, axis=0)
        self.DD = np.diff(np.eye(self.nD), 2, axis=0)
        ymin = min(float(np.min(Y)) for _, Y in groups)
        ymax = max(float(np.max(Y)) for _, Y in groups)
        self.w = w
        # FFT window [y0, y0 + P): every observation and the support of every kernel fit without wrap-around
        self.y0 = np.floor((min(ymin, 0.0) - 1.0) / w) * w
        span = max(ymax, L) + 1.0 - self.y0
        self.N = 2 * int(np.ceil(span / w / 2))
        self.P = self.N * w
        self.dat = []
        for F, Y in groups:
            b = np.rint((Y.ravel() - self.y0) / w).astype(np.int64)
            ub, inv = np.unique(b, return_inverse=True)
            n = Y.shape[1]
            self.dat.append(dict(F=F, ub=ub, yb=self.y0 + ub * w, bidx=inv.astype(np.int64),
                                 starts=np.arange(Y.shape[0], dtype=np.int64) * n,
                                 lens=np.full(Y.shape[0], n, np.int64)))

    def n_par(self):
        return self.nG - 1 + self.nD + 4

    def unpack(self, th):
        """theta = [G knots (one fixed at 0) | log D knots | log lam | log k12 | log k21 | log s]"""
        gG = np.insert(th[: self.nG - 1], self.gfix, 0.0)
        o = self.nG - 1 + self.nD
        return gG, th[self.nG - 1: o], th[o], th[o + 1], th[o + 2], th[o + 3]

    def _kernel(self, U, a, s, d):
        """Kernel table on the data bins of one force for one substate (nearest-neighbour rates a)."""
        M, dt, X = self.M, self.dt, self.x
        ep = np.exp(-(U[1:] - U[:-1]) / 2)
        em = 1.0 / ep
        diag = np.zeros(M)
        diag[:-1] -= a * ep
        diag[1:] -= a * em
        S = np.diag(diag) + np.diag(a, 1) + np.diag(a, -1)
        R = np.exp(0.5 * (U[:, None] - U[None, :]))
        ker = dict(a=a, ep=ep, em=em, R=R)
        if self.mode == "exact":
            K = min(int(np.ceil(7.0 / max(s, 0.1) * self.P / (2 * np.pi))), self.N // 2 - 1)
            u = 2 * np.pi * np.arange(K + 1) / self.P
            gk = np.exp(-0.5 * s * s * u * u)
            shift = np.exp(-1j * u * self.y0)
            Bk = dt * S[None, :, :] + 1j * u[:, None, None] * np.diag(X)[None, :, :]
            lam, V = np.linalg.eig(Bk)
            Vi = np.linalg.inv(V)
            E = np.matmul(V * np.exp(lam)[:, None, :], Vi)
            phi = gk[:, None, None] * E * R[None, :, :]
            cc = np.zeros((self.N // 2 + 1, M, M), complex)
            cc[: K + 1] = np.conj(phi * shift[:, None, None])
            pk = np.fft.irfft(cc, n=self.N, axis=0) * (self.N / self.P)
            ker.update(u=u, gk=gk, shift=shift, lam=lam, V=V, Vi=Vi, phi=phi, K=K,
                       Kb=np.ascontiguousarray(pk[d["ub"]]))
        else:
            lam_s, Vs = np.linalg.eigh(S)
            Pm = (Vs * np.exp(dt * lam_s)) @ Vs.T * R
            em_ = np.exp(-0.5 * ((d["yb"][:, None] - X[None, :]) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
            ker.update(lam_s=lam_s, Vs=Vs, Pm=Pm, em_=em_, Kb=np.ascontiguousarray(Pm[None, :, :] * em_[:, None, :]))
        return ker

    def _adjoint(self, ker, W, d, s):
        """dlogL w.r.t. U (via the kernel), w.r.t. the rates a, and w.r.t. s, given W = dlogL/dKb."""
        M, dt = self.M, self.dt
        R, ep, em, a = ker["R"], ker["ep"], ker["em"], ker["a"]
        if self.mode == "exact":
            u, gk, shift, lam, V, Vi, phi, K = (ker[k] for k in ("u", "gk", "shift", "lam", "V", "Vi", "phi", "K"))
            Wf = np.zeros((self.N, M, M))
            Wf[d["ub"]] = W
            Zh = np.fft.fft(Wf, axis=0)[: K + 1] * (2.0 / self.P)
            Zh[0] *= 0.5
            Z = Zh * shift[:, None, None]
            ZP = Z * phi
            Y = np.real(ZP.sum(axis=0))
            ds = np.sum(np.real(ZP.sum(axis=(1, 2))) * (-s * u * u))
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
            Pm, lam_s, Vs, em_ = ker["Pm"], ker["lam_s"], ker["Vs"], ker["em_"]
            WP = np.einsum("bij,bj->ij", W, em_)
            z = (d["yb"][:, None] - self.x[None, :]) / s
            ds = np.einsum("bij,bij->", W * Pm[None, :, :], (em_ * (z * z - 1) / s)[:, None, :])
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
        da = dt * (go - gd[:-1] * ep - gd[1:] * em)
        return dU, da, ds

    def nll(self, th):
        gG, gD, llam, lk12, lk21, ls = self.unpack(th)
        s, lam_, k12, k21 = np.exp(ls), np.exp(llam), np.exp(lk12), np.exp(lk21)
        G = self.BG @ gG
        a = np.exp(self.BD @ gD) / self.h ** 2
        M, X = self.M, self.x
        P2, pst = switch_matrix(k12, k21, self.dt)
        total = 0.0
        dG = np.zeros(M)
        dA = np.zeros(M - 1)
        dlam = 0.0
        ds = 0.0
        dPsum = np.zeros((2, 2))
        dpst = np.zeros(2)
        for d in self.dat:
            U = G - d["F"] / self.kT * X
            k0 = self._kernel(U, a, s, d)
            k1 = self._kernel(U, a * lam_, s, d)
            pi0 = np.exp(-(U - U.min()))
            pi0 /= pi0.sum()
            a0 = np.outer(pst, pi0)
            W0 = np.zeros_like(k0["Kb"])
            W1 = np.zeros_like(k1["Kb"])
            dP = np.zeros((2, 2))
            v0 = np.zeros((2, M))
            total += _fwd_bwd(k0["Kb"], k1["Kb"], P2, d["bidx"], d["starts"], d["lens"], a0, W0, W1, dP, v0, NTHREADS)
            dU0, da0, ds0 = self._adjoint(k0, W0, d, s)
            dU1, da1, ds1 = self._adjoint(k1, W1, d, s)
            dU = dU0 + dU1
            ds += ds0 + ds1
            dA += da0 + da1 * lam_                       # rates of substate 2 are lam * a
            dlam += np.sum(da1 * a) * lam_               # d/dlog lam
            vpi = pst @ v0                                # alpha0 = pst (x) pi0
            dU += -pi0 * vpi + pi0 * np.sum(pi0 * vpi)
            dpst += v0 @ pi0
            dPsum += dP
            dG += dU
        d2G = self.DG @ gG
        d2D = self.DD @ gD
        val = -total + np.sum(d2G ** 2) + np.sum(d2D ** 2)
        gk = np.zeros(2)                                  # closed-form P and stationary law: central differences
        for idx in range(2):
            e = 1e-6
            kp, kq = [k12, k21], [k12, k21]
            kp[idx] *= np.exp(e)
            kq[idx] *= np.exp(-e)
            Pp, sp = switch_matrix(kp[0], kp[1], self.dt)
            Pq, sq = switch_matrix(kq[0], kq[1], self.dt)
            gk[idx] = np.sum(dPsum * (Pp - Pq) / (2 * e)) + np.sum(dpst * (sp - sq) / (2 * e))
        ggG = -(self.BG.T @ dG) + 2 * self.DG.T @ d2G
        ggD = -(self.BD.T @ (dA * a)) + 2 * self.DD.T @ d2D
        return val, np.concatenate([np.delete(ggG, self.gfix), ggD, [-dlam, -gk[0], -gk[1], -ds * s]])

    def chain(self, th, F, scale=None):
        """Generator blocks of the fitted augmented chain at force F (substate 1, substate 2) and the switching
        rates; scale overrides the substate factors (used by the quenched/annealed science controls)."""
        gG, gD, llam, lk12, lk21, _ = self.unpack(th)
        U = self.BG @ gG - F / self.kT * self.x
        a = np.exp(self.BD @ gD) / self.h ** 2
        dU = U[1:] - U[:-1]
        M = self.M
        out = []
        for sc in (scale if scale is not None else (1.0, np.exp(llam))):
            up, dn = sc * a * np.exp(-dU / 2), sc * a * np.exp(dU / 2)
            Q = np.zeros((M, M))
            i = np.arange(M - 1)
            Q[i, i + 1] = up
            Q[i + 1, i] = dn
            Q[i, i] -= up
            Q[i + 1, i + 1] -= dn
            out.append(Q)
        return out, np.exp(lk12), np.exp(lk21)


def chain_mfpt(model, th, F, qs, qe):
    """Mean first-passage time (ms) of the fitted augmented chain at force F from q_start to q_end: cells with centre
    below q_end transient in both substates, substate at the start from the stationary law, interpolated at q_start."""
    (Q1, Q2), k12, k21 = model.chain(th, F)
    ne = int(np.sum(model.x < qe))
    I = np.eye(ne)
    A = np.block([[Q1[:ne, :ne] - k12 * I, k12 * I], [k21 * I, Q2[:ne, :ne] - k21 * I]])
    T = np.linalg.solve(A, -np.ones(2 * ne))
    p1 = k21 / (k12 + k21)
    return float(p1 * np.interp(qs, model.x[:ne], T[:ne]) + (1 - p1) * np.interp(qs, model.x[:ne], T[ne:]))


def initial_theta(model, groups, kT, s):
    """Free energy from the pooled histograms (Boltzmann inversion, force removed), D = 0.3, lam = 4, holding times
    300 ms, the given s."""
    edges = np.linspace(0.0, L, 49)
    xc = 0.5 * (edges[1:] + edges[:-1])
    acc = np.zeros(len(xc))
    for F, Y in groups:
        hist, _ = np.histogram(np.clip(Y.ravel(), 1e-6, L - 1e-6), edges, density=True)
        g = -np.log(np.maximum(hist, 1e-4)) + F / kT * xc
        acc += g - np.interp(L / 2, xc, g)
    gG = np.interp(model.kG, xc, acc / len(groups))
    gG -= gG[model.gfix]
    return np.concatenate([np.delete(gG, model.gfix), np.full(model.nD, np.log(0.3)),
                           [np.log(4.0), np.log(1 / 300.0), np.log(1 / 300.0), np.log(s)]])


def fit(model, th0, maxiter, ftol):
    """L-BFGS-B; log s held at its given value; log lam and the log switching rates bounded."""
    bounds = [(None, None)] * (len(th0) - 4) + [(np.log(1 / 12.0), np.log(12.0)), (np.log(1e-5), np.log(0.05)),
                                                (np.log(1e-5), np.log(0.05)), (th0[-1], th0[-1])]
    r = minimize(model.nll, th0, jac=True, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=maxiter, maxcor=20, ftol=ftol))
    return r.x


def load(data_dir):
    setup = json.load(open(os.path.join(data_dir, "setup.json")))
    query = json.load(open(os.path.join(data_dir, "query.json")))
    frames = pd.read_csv(os.path.join(data_dir, "frames.csv")).sort_values(["trace", "frame"])
    force_of = {int(k): float(v) for k, v in setup["trace_force_pN"].items()}
    groups = {}
    for tr, sub in frames.groupby("trace"):
        groups.setdefault(force_of[int(tr)], []).append(sub["position_nm"].to_numpy(float))
    grouped = []
    for F in sorted(groups):
        n = min(len(y) for y in groups[F])
        grouped.append((F, np.array([y[:n] for y in groups[F]])))
    return grouped, setup, query


def estimate(grouped, setup, mode="exact"):
    """Coarse-to-fine maximum likelihood; returns the fitted model (M = 48) and its parameters."""
    kT, dt, s = float(setup["kT_pN_nm"]), float(setup["frame_interval_ms"]), float(setup["noise_sd_nm"])
    coarse = Model(grouped, kT, dt, M=24, mode=mode)                 # warm start (same parameters, coarser grid)
    th = fit(coarse, initial_theta(coarse, grouped, kT, s), 400, 1e-9)
    model = Model(grouped, kT, dt, M=48, mode=mode)
    th = fit(model, th, 400, 1e-10)
    return model, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    set_num_threads(NTHREADS)
    t0 = time.time()
    grouped, setup, query = load(args.data_dir)
    model, th = estimate(grouped, setup)
    out = {f"log10_mfpt_{k + 1}": float(np.log10(chain_mfpt(model, th, F, query["q_start_nm"], query["q_end_nm"])))
           for k, F in enumerate(query["forces_pN"])}
    with open(args.output, "w") as fh:
        json.dump(out, fh)
    print(f"done in {time.time() - t0:.0f} s: {out}", flush=True)


if __name__ == "__main__":
    main()
