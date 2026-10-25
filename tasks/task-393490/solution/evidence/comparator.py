"""Structurally independent comparator: the exact exposure-averaged likelihood with a different model class and
different discretisation from the reference (solution/estimate.py).

usage: python comparator.py <dataset dir> [--hidden]   -> appends one JSON record to fits.jsonl

G(q)      = Gaussian radial-basis expansion (centres every 0.5 nm, width 0.6 nm) plus a linear term
disorder  = two substates (diffusivity factors 1 and lam), switching between frames (closed-form 2x2 matrix)
log D(q)  = piecewise linear on 7 nodes
generator = Scharfetter-Gummel (Bernoulli-function) rates on M = 56 cells (32-cell warm start), symmetrised by
            detailed balance
answer    = the fitted chain's own mean first-passage time (as the reference)
kernel    = Fourier inversion of exp(dt Q + i u X) by eigendecomposition of the non-symmetric
            tilted generator; gradient by the Daleckii-Krein formula
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import hashlib
import json
import sys
import time

import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from estimate import _fwd_bwd as fwd_bwd_par, switch_matrix  # noqa: E402  (generic forward-backward loop, 2x2 switching)



def bern(x):
    """B(x) = x / (e^x - 1) and its derivative."""
    x = np.asarray(x, float)
    out = np.empty_like(x); d = np.empty_like(x)
    sm = np.abs(x) < 1e-4
    xs = x[sm]
    out[sm] = 1 - xs / 2 + xs * xs / 12
    d[sm] = -0.5 + xs / 6
    xl = x[~sm]
    em1 = np.expm1(xl)
    out[~sm] = xl / em1
    d[~sm] = (em1 - xl * np.exp(xl)) / em1 ** 2
    return out, d


def srat(x):
    """r(x) = sqrt(B(x) B(-x)) = (x/2) / sinh(x/2) and its derivative."""
    x = np.asarray(x, float)
    h = 0.5 * x
    out = np.empty_like(x); d = np.empty_like(x)
    sm = np.abs(h) < 1e-4
    out[sm] = 1 - h[sm] ** 2 / 6
    d[sm] = -h[sm] / 6
    hl = h[~sm]
    sh = np.sinh(hl)
    out[~sm] = hl / sh
    d[~sm] = 0.5 * (sh - hl * np.cosh(hl)) / sh ** 2
    return out, d


class Comparator:
    def __init__(self, kT, L=12.0, M=64, rbf_step=0.5, rbf_width=0.6, nD=7, dt=1.0, w=0.05, N=400, y0=-4.0,
                 smin=0.25, nthreads=2, ridge=0.05, pen_lin=0.0):
        self.kT = kT
        self.L, self.M, self.dt = L, M, dt
        self.h = L / M
        self.x = (np.arange(M) + 0.5) * self.h
        self.xh = np.arange(1, M) * self.h
        self.cent = np.arange(0.0, L + 1e-9, rbf_step)
        self.BG = np.column_stack([np.exp(-0.5 * ((self.x[:, None] - self.cent[None, :]) / rbf_width) ** 2),
                                   self.x - L / 2])
        self.rbf_width = rbf_width
        self.nodes = np.linspace(0, L, nD)
        # piecewise-linear interpolation matrix at interfaces
        self.BD = np.zeros((M - 1, nD))
        for r, q in enumerate(self.xh):
            k = min(np.searchsorted(self.nodes, q) - 1, nD - 2)
            k = max(k, 0)
            t = (q - self.nodes[k]) / (self.nodes[k + 1] - self.nodes[k])
            self.BD[r, k] = 1 - t; self.BD[r, k + 1] = t
        self.nG = self.BG.shape[1]; self.nD = nD
        self.w, self.N = w, N
        self.P = w * N
        self.y0 = y0
        self.smin = smin
        self.nthreads = nthreads
        self.ridge = ridge
        self.DD = np.diff(np.eye(nD), 2, axis=0)

    def n_par(self):
        return self.nG + self.nD + 4

    def set_data(self, forces, traces):
        self.dat = []
        for F, Y in zip(forces, traces):
            Y = np.atleast_2d(np.asarray(Y, float))
            b = np.rint((Y.ravel() - self.y0) / self.w).astype(np.int64)
            ub, inv = np.unique(b, return_inverse=True)
            lens = np.full(Y.shape[0], Y.shape[1], np.int64)
            starts = np.arange(Y.shape[0], dtype=np.int64) * Y.shape[1]
            self.dat.append(dict(F=F, ub=ub, bidx=inv.astype(np.int64), starts=starts, lens=lens))

    def _kernel(self, U, a, s, d, u, gk, shift, K):
        """Kernel table on the data bins for one substate (SG rates a B(+-dU), symmetrised by detailed balance)."""
        M, dt, X = self.M, self.dt, self.x
        dU_ = U[1:] - U[:-1]
        bp, dbp = bern(dU_)
        bm, dbm = bern(-dU_)
        r, dr = srat(dU_)
        diag = np.zeros(M)
        diag[:-1] -= a * bp
        diag[1:] -= a * bm
        S = np.diag(diag) + np.diag(a * r, 1) + np.diag(a * r, -1)
        R = np.exp(0.5 * (U[:, None] - U[None, :]))
        Bk = dt * S[None, :, :] + 1j * u[:, None, None] * np.diag(X)[None, :, :]
        lam, V = np.linalg.eig(Bk)
        Vi = np.linalg.inv(V)
        E = np.matmul(V * np.exp(lam)[:, None, :], Vi)
        phi = gk[:, None, None] * E * R[None, :, :]
        cc = np.zeros((self.N // 2 + 1, M, M), complex)
        cc[: K + 1] = np.conj(phi * shift[:, None, None])
        pk = np.fft.irfft(cc, n=self.N, axis=0) * (self.N / self.P)
        return dict(Kb=np.ascontiguousarray(pk[d["ub"]]), bp=bp, dbp=dbp, bm=bm, dbm=dbm, r=r, dr=dr, R=R,
                    lam=lam, V=V, Vi=Vi, phi=phi, a=a)

    def _adjoint(self, c, W, d, s, u, gk, shift, K):
        """dlogL w.r.t. U, the rates a and s for one substate, from W = dlogL/dKb."""
        M, dt = self.M, self.dt
        Wf = np.zeros((self.N, M, M))
        Wf[d["ub"]] = W
        Zh = np.fft.fft(Wf, axis=0)[: K + 1] * (2.0 / self.P)
        Zh[0] *= 0.5
        Z = Zh * shift[:, None, None]
        ZP = Z * c["phi"]
        Y = np.real(ZP.sum(axis=0))
        ds = np.sum(np.real(ZP.sum(axis=(1, 2))) * (-s * u * u))
        dU = 0.5 * (Y.sum(axis=1) - Y.sum(axis=0))
        Zt = Z * gk[:, None, None] * c["R"][None, :, :]
        lam = c["lam"]
        el = np.exp(lam)
        dl = lam[:, :, None] - lam[:, None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            Phi = (el[:, :, None] - el[:, None, :]) / dl
        small = np.abs(dl) < 1e-10
        if small.any():
            Phi = np.where(small, np.exp(0.5 * (lam[:, :, None] + lam[:, None, :])), Phi)
        ViT = np.swapaxes(c["Vi"], 1, 2)
        VT = np.swapaxes(c["V"], 1, 2)
        H = np.matmul(np.matmul(VT, Zt), ViT) * Phi
        Gam = dt * np.real(np.matmul(np.matmul(ViT, H), VT)).sum(axis=0)
        gd = np.diag(Gam)
        go = np.diag(Gam, 1) + np.diag(Gam, -1)
        a = c["a"]
        da = go * c["r"] - gd[:-1] * c["bp"] - gd[1:] * c["bm"]
        ddU = go * a * c["dr"] - gd[:-1] * a * c["dbp"] + gd[1:] * a * c["dbm"]
        dU[1:] += ddU
        dU[:-1] -= ddU
        return dU, da, ds

    def nll(self, th, grad=True):
        """theta = [RBF coefficients + linear term | log-D nodes | log lam | log k12 | log k21 | log s]"""
        c = th[: self.nG]
        lD = th[self.nG: self.nG + self.nD]
        llam, lk12, lk21, ls = th[-4:]
        s, lam_, k12, k21 = np.exp(ls), np.exp(llam), np.exp(lk12), np.exp(lk21)
        G = self.BG @ c
        a = np.exp(self.BD @ lD) / self.h ** 2
        M, X = self.M, self.x
        K = min(int(np.ceil(7.0 / max(s, self.smin) * self.P / (2 * np.pi))), self.N // 2 - 1)
        u = 2 * np.pi * np.arange(K + 1) / self.P
        gk = np.exp(-0.5 * s * s * u * u)
        shift = np.exp(-1j * u * self.y0)
        P2, pst = switch_matrix(k12, k21, self.dt)
        total = 0.0
        dG = np.zeros(M)
        dA = np.zeros(M - 1)
        dlam = 0.0
        dls = 0.0
        dPsum = np.zeros((2, 2))
        dpst = np.zeros(2)
        for d in self.dat:
            U = G - d["F"] / self.kT * X
            c0 = self._kernel(U, a, s, d, u, gk, shift, K)
            c1 = self._kernel(U, a * lam_, s, d, u, gk, shift, K)
            pi0 = np.exp(-(U - U.min()))
            pi0 /= pi0.sum()
            W0 = np.zeros_like(c0["Kb"])
            W1 = np.zeros_like(c1["Kb"])
            dP = np.zeros((2, 2))
            v0 = np.zeros((2, M))
            total += fwd_bwd_par(c0["Kb"], c1["Kb"], P2, d["bidx"], d["starts"], d["lens"], np.outer(pst, pi0),
                                 W0, W1, dP, v0, self.nthreads)
            if not grad:
                continue
            dU0, da0, ds0 = self._adjoint(c0, W0, d, s, u, gk, shift, K)
            dU1, da1, ds1 = self._adjoint(c1, W1, d, s, u, gk, shift, K)
            dU = dU0 + dU1
            dls += ds0 + ds1
            dA += da0 + da1 * lam_
            dlam += np.sum(da1 * a) * lam_
            vpi = pst @ v0
            dU += -pi0 * vpi + pi0 * np.sum(pi0 * vpi)
            dpst += v0 @ pi0
            dPsum += dP
            dG += dU
        d2D = self.DD @ lD
        val = -total + self.ridge * np.sum(c[:-1] ** 2) + np.sum(d2D ** 2)
        if not grad:
            return val
        gsw = np.zeros(2)
        for idx in range(2):
            e = 1e-6
            kp, kq = [k12, k21], [k12, k21]
            kp[idx] *= np.exp(e)
            kq[idx] *= np.exp(-e)
            Pp, sp = switch_matrix(kp[0], kp[1], self.dt)
            Pq, sq = switch_matrix(kq[0], kq[1], self.dt)
            gsw[idx] = np.sum(dPsum * (Pp - Pq) / (2 * e)) + np.sum(dpst * (sp - sq) / (2 * e))
        gc = -(self.BG.T @ dG)
        gc[:-1] += 2 * self.ridge * c[:-1]
        glD = -(self.BD.T @ (dA * a)) + 2 * self.DD.T @ d2D
        return val, np.concatenate([gc, glD, [-dlam, -gsw[0], -gsw[1], -dls * s]])

    def functions(self, th):
        c = th[: self.nG]; lD = th[self.nG: self.nG + self.nD]
        cent, wdt, L = self.cent, self.rbf_width, self.L

        def G(q):
            q = np.asarray(q, float)
            return np.exp(-0.5 * ((q[..., None] - cent) / wdt) ** 2) @ c[:-1] + c[-1] * (q - L / 2)

        def D(q):
            return np.exp(np.interp(q, self.nodes, lD))
        return G, D, np.exp(th[-1])


def chain_mfpt(m, th, F, qs, qe):
    """Mean first-passage time (ms) of the fitted two-substate Scharfetter-Gummel chain at force F from q_start to
    q_end (cells with centre below q_end transient, stationary substate at the start), interpolated at q_start."""
    c = th[: m.nG]
    lD = th[m.nG: m.nG + m.nD]
    lam_, k12, k21 = np.exp(th[-4]), np.exp(th[-3]), np.exp(th[-2])
    U = m.BG @ c - F / m.kT * m.x
    a = np.exp(m.BD @ lD) / m.h ** 2
    dU = U[1:] - U[:-1]
    M = m.M
    ne = int(np.sum(m.x < qe))
    Qs = []
    for sc in (1.0, lam_):
        up, dn = sc * a * bern(dU)[0], sc * a * bern(-dU)[0]
        Q = np.zeros((M, M))
        i = np.arange(M - 1)
        Q[i, i + 1] = up
        Q[i + 1, i] = dn
        Q[i, i] -= up
        Q[i + 1, i + 1] -= dn
        Qs.append(Q[:ne, :ne])
    I = np.eye(ne)
    A = np.block([[Qs[0] - k12 * I, k12 * I], [k21 * I, Qs[1] - k21 * I]])
    T = np.linalg.solve(A, -np.ones(2 * ne))
    p1 = k21 / (k12 + k21)
    return float(p1 * np.interp(qs, m.x[:ne], T[:ne]) + (1 - p1) * np.interp(qs, m.x[:ne], T[ne:]))


def load(d, hidden):
    pre = "hidden_" if hidden else ""
    setup = json.load(open(os.path.join(d, pre + "setup.json")))
    query = json.load(open(os.path.join(d, pre + "query.json")))
    frames = pd.read_csv(os.path.join(d, pre + "frames.csv")).sort_values(["trace", "frame"])
    force_of = {int(k): float(v) for k, v in setup["trace_force_pN"].items()}
    groups = {}
    for tr, sub in frames.groupby("trace"):
        groups.setdefault(force_of[int(tr)], []).append(sub["position_nm"].to_numpy(float))
    return [(F, np.array(groups[F])) for F in sorted(groups)], setup, query


def initial(m, grouped, kT, s):
    """Least-squares RBF fit to the pooled histogram free energy; D = 0.3, lam = 3, holding times 500 ms; the given s."""
    edges = np.linspace(0, m.L, 49)
    xc = 0.5 * (edges[1:] + edges[:-1])
    acc = np.zeros(len(xc))
    for F, Y in grouped:
        h, _ = np.histogram(np.clip(Y.ravel(), 0.01, m.L - 0.01), edges, density=True)
        g = -np.log(np.maximum(h, 1e-4)) + F / kT * xc
        acc += g - g.mean()
    g = acc / len(grouped)
    B = np.column_stack([np.exp(-0.5 * ((xc[:, None] - m.cent[None, :]) / m.rbf_width) ** 2), xc - m.L / 2])
    c = np.linalg.solve(B.T @ B + 0.1 * np.eye(B.shape[1]), B.T @ g)
    return np.concatenate([c, np.log(0.3) * np.ones(m.nD), [np.log(3.0), np.log(1 / 500.0), np.log(1 / 500.0),
                                                            np.log(s)]])


def main():
    d = sys.argv[1]
    hidden = "--hidden" in sys.argv
    with open(os.path.join(d, ("hidden_" if hidden else "") + "frames.csv"), "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()            # taken before the fit
    t0 = time.time()
    grouped, setup, query = load(d, hidden)
    kT, s = setup["kT_pN_nm"], float(setup["noise_sd_nm"])
    ymin = min(Y.min() for _, Y in grouped)
    y0 = np.floor((min(ymin, 0.0) - 1.0) / 0.05) * 0.05
    # coarse-to-fine: the parameters (RBF coefficients, log-D nodes, log s) do not depend on the grid
    th = None
    for M, maxiter, ftol in ((32, 400, 1e-9), (56, 400, 1e-10)):
        m = Comparator(kT, M=M, dt=setup["frame_interval_ms"], y0=y0)
        m.set_data([g[0] for g in grouped], [g[1] for g in grouped])
        th0 = initial(m, grouped, kT, s) if th is None else th
        bounds = [(None, None)] * (len(th0) - 4) + [(np.log(1 / 12.0), np.log(12.0)), (np.log(1e-5), np.log(0.05)),
                                                    (np.log(1e-5), np.log(0.05)), (th0[-1], th0[-1])]
        r = minimize(m.nll, th0, jac=True, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=maxiter, maxcor=20, ftol=ftol))
        th = r.x
    vals = [float(np.log10(chain_mfpt(m, r.x, F, query["q_start_nm"], query["q_end_nm"]))) for F in query["forces_pN"]]
    rec = {"method": "comparator", "dataset": os.path.basename(os.path.normpath(d)), "sha256": digest,
           "answer": {"log10_mfpt_1": vals[0], "log10_mfpt_2": vals[1]}, "seconds": round(time.time() - t0, 1),
           "iterations": int(r.nit), "nll": float(r.fun)}
    out = os.environ.get("FITS_OUT", os.path.join(HERE, "fits.jsonl"))
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
