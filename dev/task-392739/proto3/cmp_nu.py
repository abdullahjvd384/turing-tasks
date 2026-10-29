"""Independent comparator: second-order (Whittle) estimator of the reproduction number.

usage: python comparator.py --data-dir DIR --output FILE.json   ->  {"reproduction_number": rho}

Structurally different from the reference (a likelihood with the undetected infections imputed as latent events):
this method never reconstructs individual infections. It fits the cross-spectra of daily counts of
  * detected importations of each age group (imported = 1) and
  * other detected cases of each age group (imported = 0)
by a Whittle (frequency-domain Gaussian) likelihood, with the exact second-order structure of the full process:
infections of (age group, detected) form a six-type linear Hawkes process with branching matrix
B = kron(D, A), D[child status, infector status] = [[1 - ps, 1 - pt], [ps, pt]], ps = pi_symptom,
pt = pi_trace + (1 - pi_trace) ps; importations (rate L(t) mu, detected with probability ps) are a Cox process.
With H = (I - B g^(v))^-1, g^ the transform of the gamma serial interval (shape 3, mean 6 days), offspring
innovations of rates Lam_O and importation spectrum S_II = diag(nu) + S_L(v) nu nu^T:
  S_OI = (H - I) S_II,   S_OO = H diag(Lam_O) H^* + (H - I) S_II (H - I)^*,
of which the detected rows and columns are observed. The level spectrum S_L >= 0 is free (piecewise constant on 8
log-spaced bands over the whole frequency range); the detected importations' own spectrum identifies it, so no form
or time scale of the level is assumed. Counts in 1-day bins (bin averaging corrected by sinc^2); one L-BFGS start.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

K = 3
SERIAL_SHAPE, SERIAL_MEAN = 3.0, 6.0


class WhittleFlag:
    def __init__(self, tim, grp, imp, T, ps, ptr, dt=1.0, nband=8):
        self.T, self.dt = T, dt
        n = int(round(T / dt))
        Y = np.zeros((n, 2 * K))
        b = np.minimum((tim / dt).astype(int), n - 1)
        np.add.at(Y, (b, grp + K * (1 - imp)), 1)              # columns: detected imports, other detected cases
        d = np.fft.rfft(Y - Y.mean(0), axis=0)[1:]
        w = 2 * np.pi * np.arange(1, len(d) + 1) / n
        v = w / dt
        self.I = np.einsum("fi,fj->fij", d, d.conj()) / n
        self.gh = (1 + 1j * v * SERIAL_MEAN / SERIAL_SHAPE) ** (-SERIAL_SHAPE)
        self.sinc2 = np.sinc(w / (2 * np.pi)) ** 2
        pt = ptr + (1 - ptr) * ps
        self.D = np.array([[1 - ps, 1 - pt], [ps, pt]])
        self.ps = ps
        edges = np.geomspace(v[0] * 0.999, v[-1] * 1.001, nband + 1)
        self.band = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, nband - 1)
        self.nband = nband
        self.rate = Y.mean(0) / dt
        self.sel = np.r_[K:2 * K, 3 * K:4 * K]                # detected rows of [importations; offspring]

    def unpack(self, x):
        return (np.exp(x[:K * K]).reshape(K, K), np.exp(x[K * K:K * K + K]),
                np.exp(x[K * K + K:K * K + K + self.nband]), np.exp(x[-1]))

    def spectrum(self, x):
        A, mu, sl, vnu = self.unpack(x)
        B = np.kron(self.D, A)
        if max(abs(np.linalg.eigvals(B))) >= 0.995:
            return None
        K2 = 2 * K
        nu = np.concatenate([mu * (1 - self.ps), mu * self.ps])
        lam_o = np.linalg.solve(np.eye(K2) - B, nu) - nu
        H = np.linalg.inv(np.eye(K2)[None] - B[None] * self.gh[:, None, None])
        Hm = H - np.eye(K2)[None]
        S = sl[self.band]
        SII = np.diag(nu)[None] + S[:, None, None] * np.outer(nu, nu)[None]
        SOI = Hm @ SII
        # offspring innovations: Poisson plus the shared-amplitude term of each parent's infectiousness (variance vnu)
        lam_all = nu + lam_o
        Se = np.diag(lam_o)[None] + vnu * (np.abs(self.gh) ** 2)[:, None, None] * (B @ np.diag(lam_all) @ B.T)[None]
        SOO = H @ Se @ np.conj(np.transpose(H, (0, 2, 1))) + Hm @ SII @ np.conj(np.transpose(Hm, (0, 2, 1)))
        F = np.concatenate([np.concatenate([SII, np.conj(np.transpose(SOI, (0, 2, 1)))], axis=2),
                            np.concatenate([SOI, SOO], axis=2)], axis=1)[:, self.sel][:, :, self.sel]
        lam = np.concatenate([nu, lam_o])[self.sel]
        white = np.diag(lam)
        return (F - white[None]) * self.dt * self.sinc2[:, None, None] + white[None] * self.dt, lam

    def nll(self, x):
        r = self.spectrum(x)
        if r is None:
            return 1e15
        f, lam = r
        try:
            Ci = np.linalg.inv(f)
            _, ld = np.linalg.slogdet(f)
        except np.linalg.LinAlgError:
            return 1e15
        val = np.sum(ld.real) + np.sum(np.einsum("fij,fji->f", Ci, self.I).real)
        # mean detected rates (the zero frequency is not in the periodogram): Poisson-scale Gaussian penalty
        return val + 0.5 * self.T * np.sum((lam - self.rate) ** 2 / np.maximum(self.rate, 1e-9))

    def fit(self):
        mu0 = np.maximum(self.rate[:K] / self.ps, 1e-3)
        x0 = np.concatenate([np.log(np.full(K * K, 0.15)), np.log(mu0), np.full(self.nband, np.log(0.05)), [0.0]])
        r = minimize(self.nll, x0, method="L-BFGS-B",
                     options={"maxiter": 4000, "maxfun": 80000, "ftol": 1e-10, "gtol": 1e-6})
        A, _, _, vnu = self.unpack(r.x)
        return A, vnu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    cases = pd.read_csv(f"{args.data_dir}/cases.csv")
    with open(f"{args.data_dir}/surveillance.json") as fh:
        surv = json.load(fh)
    W = WhittleFlag(cases["onset"].to_numpy(float), cases["age_group"].to_numpy(int), cases["imported"].to_numpy(int),
                    float(surv["days"]), float(surv["pi_symptom"]), float(surv["pi_trace"]))
    A, vnu = W.fit()
    with open(args.output, "w") as fh:
        json.dump({"reproduction_number": float(max(abs(np.linalg.eigvals(A)))), "infectiousness_variance": float(vnu)},
                  fh)


if __name__ == "__main__":
    main()
