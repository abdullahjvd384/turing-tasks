"""Reference solution of task 392739 (v2): reproduction number of a traced outbreak with unrecorded importations.

python3 estimate.py --data-dir <DIR> --output <FILE>

Model (instruction.md): infections form a three-type branching process in continuous time; an infection of age group j
causes infections of group i at rate A[i][j] g(s) at lag s, g the gamma serial-interval density (shape 3, mean 6 days).
Importations of group i arrive at rate mu_i V(t) eta(t): V the published travel volume, mu unknown, eta a hidden
positive factor with mean 1, independent of V and of the epidemic, of unknown form and time scale. An infection whose
infector was detected is found by tracing with probability pi_trace; an infection not found by tracing (every
importation included) is detected through symptoms with probability pi_symptom. The line list does not say which
cases were imported. Wanted: the spectral radius of A.

Why the structure matters.
  * With detection depending on the infector's status, the complete process is a six-type linear Hawkes process over
    (age group, detected) with matrix B = kron(D, A), D = [[1 - pi_symptom, 1 - p_t], [pi_symptom, p_t]],
    p_t = pi_trace + (1 - pi_trace) pi_symptom; the detected cases are one block of it, the rest is latent.
  * The usual estimator conditions on the observed history (a conditional intensity in the past cases). Here the past
    cases carry eta, and eta also drives the next importations, so the history is correlated with the unexplained
    part of the intensity: the clustering of importation bursts is read as transmission (biased upward), and a
    smooth or flexible importation factor cannot separate a factor that moves within days from transmission that acts
    within days. Neither the form nor the time scale of eta is known.
  * What is exact whatever eta is: (1) given V, the expected detected counts are the six-type response to mu V,
    E d_Y(w) = T(w) mu d_V(w) in the Fourier domain (eta has mean 1 and is independent of V and of the epidemic);
    (2) the second-order structure of the residual is the six-type cluster spectrum H diag(lambda) H^* (detected rows)
    plus importation noise T mu mu^T T^* S_e(w), which is rank one across the age groups because the three groups share
    eta. S_e is left free on ten log-spaced frequency bands (no form, no time scale), so eta is integrated out exactly at
    second order; the cluster spectrum and the response carry R.

Method: complex-Gaussian Whittle likelihood of the daily detected counts by age group given the travel series (all
Fourier frequencies; the lagged part of every transfer function is corrected for daily binning by sinc^2), plus a
Poisson-scale penalty tying the model's mean detected rates to the observed ones. Parameters: log A (9), log mu (3),
log S_e on 10 bands. Four L-BFGS starts (two uniform matrices, two random) in two processes; the best likelihood wins.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                  # noqa: E402
import json                                      # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np                               # noqa: E402
from scipy.optimize import minimize              # noqa: E402

K = 3
SERIAL_SHAPE, SERIAL_MEAN = 3.0, 6.0
NBAND = 10


def load(data_dir):
    raw = np.loadtxt(os.path.join(data_dir, "cases.csv"), delimiter=",", skiprows=1, ndmin=2)
    V = np.loadtxt(os.path.join(data_dir, "travel.csv"), delimiter=",", skiprows=1, ndmin=2)[:, 1]
    with open(os.path.join(data_dir, "surveillance.json")) as fh:
        s = json.load(fh)
    return raw[:, 0], raw[:, 1].astype(int), V, s


class Whittle:
    def __init__(self, tim, grp, V, ps, pt_trace, detect=None, noise=True):
        n = len(V)
        self.n = n
        Y = np.zeros((n, K))
        np.add.at(Y, (np.minimum(tim.astype(int), n - 1), grp), 1)
        self.rate = Y.mean(0)
        self.vbar = V.mean()
        self.dY = np.fft.rfft(Y - Y.mean(0), axis=0)[1:]
        self.dV = np.fft.rfft(V - V.mean())[1:]
        w = 2 * np.pi * np.arange(1, len(self.dY) + 1) / n
        scale = SERIAL_MEAN / SERIAL_SHAPE
        self.gh = (1 + 1j * w * scale) ** (-SERIAL_SHAPE)
        self.s2 = np.sinc(w / (2 * np.pi)) ** 2
        p_t = pt_trace + (1 - pt_trace) * ps
        # detect: optional (p_undetected_parent, p_detected_parent) override (science control: tracing ignored)
        p0, p1 = (ps, p_t) if detect is None else detect
        self.D = np.array([[1 - p0, 1 - p1], [p0, p1]])
        self.p_imp = p0
        edges = np.geomspace(w[0] * 0.999, w[-1] * 1.001, NBAND + 1)
        self.band = np.clip(np.searchsorted(edges, w, side="right") - 1, 0, NBAND - 1)
        self.entry = np.concatenate([np.diag(np.full(K, 1 - p0)), np.diag(np.full(K, p0))])
        self.noise = noise                                   # False: science control eta_ignored

    def unpack(self, x):
        return np.exp(x[:9]).reshape(K, K), np.exp(x[9:12]), np.exp(x[12:])

    def nll(self, x):
        A, mu, se = self.unpack(x)
        B = np.kron(self.D, A)
        if max(abs(np.linalg.eigvals(B))) >= 0.995:
            return 1e15
        I6 = np.eye(2 * K)
        H = np.linalg.inv(I6[None] - B[None] * self.gh[:, None, None])
        Hb = I6[None] + (H - I6[None]) * self.s2[:, None, None]
        Tm = (Hb @ self.entry)[:, K:, :]                     # detected response to one importation of each group
        nu = np.concatenate([mu * self.vbar * (1 - self.p_imp), mu * self.vbar * self.p_imp])
        lam = np.linalg.solve(I6 - B, nu)
        Hd = H[:, K:, :]
        clus = np.einsum("fik,k,fjk->fij", Hd, lam, Hd.conj())
        white = np.diag(lam[K:])
        S = white[None] + (clus - white[None]) * self.s2[:, None, None]
        tm = Tm @ mu
        if self.noise:
            S = S + np.einsum("fi,fj->fij", tm, tm.conj()) * se[self.band][:, None, None]
        res = self.dY - tm * self.dV[:, None]
        try:
            Si = np.linalg.inv(S)
            _, ld = np.linalg.slogdet(S)
        except np.linalg.LinAlgError:
            return 1e15
        q = np.einsum("fi,fij,fj->f", res.conj(), Si, res).real / self.n
        pen = 0.5 * self.n * np.sum((lam[K:] - self.rate) ** 2 / np.maximum(self.rate, 1e-9))
        return float(np.sum(ld.real) + np.sum(q) + pen)

    def start(self, a0):
        return np.concatenate([np.log(a0), np.log(np.maximum(self.rate, 1e-3) / self.vbar), np.full(NBAND, np.log(0.05))])


def _solve(args):
    data, a0, detect, noise = args
    W = Whittle(*data, detect=detect, noise=noise)
    r = minimize(W.nll, W.start(a0), method="L-BFGS-B",
                 options={"maxiter": 5000, "maxfun": 200000, "ftol": 1e-13, "gtol": 1e-8})
    return r.fun, r.x


def fit(tim, grp, V, ps, pt_trace, detect=None, noise=True, workers=2):
    rng = np.random.default_rng(0)
    starts = [np.full(9, 0.08), np.full(9, 0.2)] + [rng.uniform(0.03, 0.35, 9) for _ in range(2)]
    data = (tim, grp, V, ps, pt_trace)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_solve, [(data, a0, detect, noise) for a0 in starts]))
    fun, x = min(res, key=lambda r: r[0])
    return np.exp(x[:9]).reshape(K, K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--variant", choices=("tracing_ignored", "eta_ignored"), default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    tim, grp, V, s = load(a.data_dir)
    ps, ptr = float(s["pi_symptom"]), float(s["pi_trace"])
    if a.variant == "tracing_ignored":
        # science control: every infection detected with one probability, matched to the detected share of a
        # branching process with this tracing at the current estimate (two passes)
        rho = 0.6
        for _ in range(2):
            pbar = ps / (1 - rho * (1 - ps) * ptr)
            A = fit(tim, grp, V, ps, ptr, detect=(pbar, pbar))
            rho = float(max(abs(np.linalg.eigvals(A))))
    else:
        A = fit(tim, grp, V, ps, ptr, noise=a.variant != "eta_ignored")
    with open(a.output, "w") as fh:
        json.dump({"reproduction_number": float(max(abs(np.linalg.eigvals(A))))}, fh)


if __name__ == "__main__":
    main()
