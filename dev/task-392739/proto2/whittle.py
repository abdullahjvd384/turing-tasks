"""Whittle estimator of the transmission matrix A from DETECTED cases only.
Full process = 2K-type linear Hawkes over (age, detected): B = kron(D, A) with D[d_child, d_parent] the detection
law given the parent's status; immigrants nu(t) = L(t) [mu (1 - pi0); mu pi0]. Spectrum of the 2K process:
F(v) = H (diag(Lam) + S_L(v) nu nu^T) H^*, H = (I - B g^(v))^-1; observed = the detected block. S_L >= 0 is free
(piecewise constant on log-spaced low-frequency bands). Counts in bins of width dt; Whittle on the Fourier frequencies."""
import numpy as np
from scipy.optimize import minimize
def counts(tim, typ, K, T, dt):
    n = int(T / dt); N = np.zeros((n, K))
    np.add.at(N, (np.minimum((tim / dt).astype(int), n - 1), typ), 1); return N
def fit(tim, typ, K, T, pi0, pi1, gshape, gmean, dt=0.25, nband=6, starts=3, seed=0, PMIN=15.0):
    N = counts(tim, typ, K, T, dt); n = len(N)
    d = np.fft.rfft(N - N.mean(0), axis=0)[1:]                      # (nf, K)
    w = 2 * np.pi * np.arange(1, len(d) + 1) / n                      # rad / bin
    v = w / dt                                                        # rad / day
    I = np.einsum("fi,fj->fij", d, d.conj()) / n                      # periodogram (count units)
    gh = (1 + 1j * v * gmean / gshape) ** (-gshape)
    sinc2 = (np.sinc(w / (2 * np.pi))) ** 2                           # bin-averaging transfer of the smooth part
    pt = pi1 + (1 - pi1) * pi0
    Dm = np.array([[1 - pi0, 1 - pt], [pi0, pt]])                     # rows: child (undet, det); cols: parent
    edges = np.geomspace(v[0], 2 * np.pi / PMIN, nband + 1)           # level bands up to periods of PMIN days
    band = np.minimum(np.searchsorted(edges, v, side="right") - 1, nband)   # nband = 'above all bands' -> 0
    rate_obs = N.mean(0) / dt
    def unpack(x):
        A = np.exp(x[:K * K]).reshape(K, K); mu = np.exp(x[K * K:K * K + K]); sl = np.exp(x[K * K + K:])
        return A, mu, np.append(sl, 0.0)
    def model(x):
        A, mu, sl = unpack(x)
        B = np.kron(Dm, A); nu = np.concatenate([mu * (1 - pi0), mu * pi0])
        if max(abs(np.linalg.eigvals(B))) >= 0.98: return None
        Lam = np.linalg.solve(np.eye(2 * K) - B, nu)
        H = np.linalg.inv(np.eye(2 * K)[None] - B[None] * gh[:, None, None])
        Hs = H[:, K:, :]                                              # detected rows
        S = sl[band]
        F = np.einsum("fik,k,fjk->fij", Hs, Lam, Hs.conj()) + S[:, None, None] * np.einsum("fi,fj->fij", Hs @ nu, (Hs @ nu).conj())
        white = np.diag(Lam[K:])
        f = (F - white[None]) * dt * sinc2[:, None, None] + white[None] * dt   # count-scale spectrum (x 2pi folded)
        return f, Lam
    def nll(x):
        r = model(x)
        if r is None: return 1e12
        f, Lam = r
        try:
            Ci = np.linalg.inv(f); sign, ld = np.linalg.slogdet(f)
        except np.linalg.LinAlgError: return 1e12
        val = np.sum(ld.real) + np.sum(np.einsum("fij,fji->f", Ci, I).real)
        # mean-rate match (the zero frequency is excluded from the periodogram)
        return val + 0.5 * n * np.sum((Lam[K:] - rate_obs) ** 2 / (rate_obs / dt / n * n))
    rng = np.random.default_rng(seed); best = None
    for s in range(starts):
        A0 = np.full((K, K), 0.15) * np.exp(0.3 * rng.normal(size=(K, K)))
        x0 = np.concatenate([np.log(A0).ravel(), np.log(rate_obs / pi0 * 0.5), np.full(nband, np.log(5.0))])
        r = minimize(nll, x0, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 60000})
        if best is None or r.fun < best.fun: best = r
    A, mu, sl = unpack(best.x)
    return A, mu, best
