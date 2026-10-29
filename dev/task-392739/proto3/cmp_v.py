"""Exact second-order (Whittle) estimator for the unflagged design: detected counts by age group, a published travel
series V, importations at rate mu_i V(t) eta(t) with eta hidden (mean 1, independent of everything, form free).

Daily bins. Mean (given V): E d_Y(w) = T(w) mu d_V(w), with T the detected response to one importation of the six-type
process (tracing-dependent detection). Residual covariance: the six-type cluster spectrum H diag(lam) H^* (detected
rows) plus a rank-one importation-noise term T mu mu^T T^* S_e(w), S_e free on log-spaced bands (no form, no time scale
of eta assumed). Gaussian (complex) Whittle likelihood over all Fourier frequencies, plus a Poisson-scale penalty on
the mean detected rates.

usage: python cmp_v.py --data-dir D --output F
"""
import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
from scipy.optimize import minimize

K = 3


class WhittleV:
    def __init__(self, tim, grp, V, T, ps, ptr, nband=10):
        n = len(V)
        self.n, self.T = n, T
        Y = np.zeros((n, K))
        np.add.at(Y, (np.minimum(tim.astype(int), n - 1), grp), 1)
        self.rate = Y.mean(0)
        self.vbar = V.mean()
        dY = np.fft.rfft(Y - Y.mean(0), axis=0)[1:]
        dV = np.fft.rfft(V - V.mean())[1:]
        w = 2 * np.pi * np.arange(1, len(dY) + 1) / n
        self.dY, self.dV = dY, dV
        self.gh = (1 + 2j * w) ** -3.0                        # gamma(3, scale 2) serial interval transform
        self.s2 = np.sinc(w / (2 * np.pi)) ** 2               # daily binning of the lagged part
        pt = ptr + (1 - ptr) * ps
        self.D = np.array([[1 - ps, 1 - pt], [ps, pt]])
        self.ps = ps
        edges = np.geomspace(w[0] * 0.999, w[-1] * 1.001, nband + 1)
        self.band = np.clip(np.searchsorted(edges, w, side="right") - 1, 0, nband - 1)
        self.nband = nband

    def unpack(self, x):
        return np.exp(x[:9]).reshape(K, K), np.exp(x[9:12]), np.exp(x[12:])

    def model(self, x):
        A, mu, se = self.unpack(x)
        B = np.kron(self.D, A)
        if max(abs(np.linalg.eigvals(B))) >= 0.995:
            return None
        I6 = np.eye(2 * K)
        H = np.linalg.inv(I6[None] - B[None] * self.gh[:, None, None])
        Hb = I6[None] + (H - I6[None]) * self.s2[:, None, None]       # lagged part binned
        imp = np.concatenate([np.diag(np.full(K, 1 - self.ps)), np.diag(np.full(K, self.ps))])  # 6 x 3 entry split
        Tm = (Hb @ imp)[:, K:, :]                                       # detected rows, per importation group
        nu = np.concatenate([mu * self.vbar * (1 - self.ps), mu * self.vbar * self.ps])
        lam = np.linalg.solve(I6 - B, nu)                               # mean rates of the six types
        Hd = H[:, K:, :]
        clus = np.einsum("fik,k,fjk->fij", Hd, lam, Hd.conj())
        white = np.diag(lam[K:])
        clus = white[None] + (clus - white[None]) * self.s2[:, None, None]
        tm = Tm @ mu                                                    # f x 3
        noise = np.einsum("fi,fj->fij", tm, tm.conj()) * se[self.band][:, None, None]
        return Tm, clus + noise, lam[K:]

    def nll(self, x):
        r = self.model(x)
        if r is None:
            return 1e15
        Tm, S, lam_det = r
        A, mu, _ = self.unpack(x)
        res = self.dY - (Tm @ mu) * self.dV[:, None]
        try:
            Si = np.linalg.inv(S)
            _, ld = np.linalg.slogdet(S)
        except np.linalg.LinAlgError:
            return 1e15
        q = np.einsum("fi,fij,fj->f", res.conj(), Si, res).real / self.n
        val = np.sum(ld.real) + np.sum(q)
        return val + 0.5 * self.n * np.sum((lam_det - self.rate) ** 2 / np.maximum(self.rate, 1e-9))

    def fit(self):
        best = None
        rng = np.random.default_rng(0)
        starts = [np.full(9, a0) for a0 in (0.08, 0.2)] + [rng.uniform(0.03, 0.35, 9) for _ in range(2)]
        for a0 in starts:
            x0 = np.concatenate([np.log(a0), np.log(np.maximum(self.rate, 1e-3) / self.vbar),
                                 np.full(self.nband, np.log(0.05))])
            r = minimize(self.nll, x0, method="L-BFGS-B",
                         options={"maxiter": 5000, "maxfun": 200000, "ftol": 1e-13, "gtol": 1e-8})
            if best is None or r.fun < best.fun:
                best = r
        self.nll_best = best.fun
        return self.unpack(best.x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    c = pd.read_csv(f"{a.data_dir}/cases.csv")
    V = pd.read_csv(f"{a.data_dir}/travel.csv")["volume"].to_numpy(float)
    s = json.load(open(f"{a.data_dir}/surveillance.json"))
    W = WhittleV(c.onset.to_numpy(float), c.age_group.to_numpy(int), V, s["days"], s["pi_symptom"], s["pi_trace"])
    A, mu, se = W.fit()
    json.dump({"reproduction_number": float(max(abs(np.linalg.eigvals(A))))}, open(a.output, "w"))


if __name__ == "__main__":
    main()
