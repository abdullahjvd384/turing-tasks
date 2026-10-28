"""Stream B comparator v2 (flagged detected importations). Second-order (Whittle) fit, structurally different from a
latent-event likelihood. Complete process: immigrants I (2K types: age x detected; Cox, intensity L(t) nu0,
nu0 = [mu (1-pi0); mu pi0]) and offspring O (2K types), X = I + O, dX = H (dI + d eps), H = (I - B g^)^-1,
B = kron(D, A), eps the offspring innovations (white, rates Lam_O), independent of I. Hence
  S_II = diag(Lam_I) + S_L nu0 nu0^T,  S_OI = (H - I) S_II,  S_OO = H diag(Lam_O) H^* + (H - I) S_II (H - I)^*.
Observed y = [detected imports (K), detected offspring (K)]. S_L(v) >= 0 is free: piecewise constant on log-spaced
bands over the whole frequency range (identified by the detected imports' own spectrum; no time-scale assumption)."""
import numpy as np
from scipy.optimize import minimize

class WhittleFlag:
    def __init__(self, tim, typ, imp, K, T, pi0, pi1, gshape, gmean, dt=0.5, nband=14):
        self.K = K; self.T = T; self.dt = dt; n = int(round(T / dt)); self.n = n
        Y = np.zeros((n, 2 * K)); b = np.minimum((tim / dt).astype(int), n - 1)
        np.add.at(Y, (b, typ + K * (1 - imp)), 1)                     # cols 0..K-1 detected imports, K..2K-1 offspring
        d = np.fft.rfft(Y - Y.mean(0), axis=0)[1:]
        w = 2 * np.pi * np.arange(1, len(d) + 1) / n; v = w / dt
        self.v = v; self.I = np.einsum("fi,fj->fij", d, d.conj()) / n
        self.gh = (1 + 1j * v * gmean / gshape) ** (-gshape)
        self.sinc2 = np.sinc(w / (2 * np.pi)) ** 2
        pt = pi1 + (1 - pi1) * pi0
        self.Dm = np.array([[1 - pi0, 1 - pt], [pi0, pt]]); self.pi0 = pi0
        edges = np.geomspace(v[0] * 0.999, v[-1] * 1.001, nband + 1)
        self.band = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, nband - 1); self.nband = nband
        self.rate = Y.mean(0) / dt
        K2 = 2 * K; self.sel = np.r_[K:K2, K2 + K:2 * K2]               # detected rows of [I; O] (4K)
    def unpack(self, x):
        K = self.K; return np.exp(x[:K * K]).reshape(K, K), np.exp(x[K * K:K * K + K]), np.exp(x[K * K + K:])
    def spectrum(self, x):
        K = self.K; K2 = 2 * K; A, mu, sl = self.unpack(x)
        B = np.kron(self.Dm, A)
        if max(abs(np.linalg.eigvals(B))) >= 0.995: return None
        nu = np.concatenate([mu * (1 - self.pi0), mu * self.pi0])
        LamX = np.linalg.solve(np.eye(K2) - B, nu); LamO = LamX - nu
        H = np.linalg.inv(np.eye(K2)[None] - B[None] * self.gh[:, None, None]); Hm = H - np.eye(K2)[None]
        S = sl[self.band]
        SII = np.diag(nu)[None] + S[:, None, None] * np.outer(nu, nu)[None]
        SOI = Hm @ SII
        SOO = np.einsum("fik,k,fjk->fij", H, LamO, H.conj()) + Hm @ SII @ np.conj(np.transpose(Hm, (0, 2, 1)))
        top = np.concatenate([SII, np.conj(np.transpose(SOI, (0, 2, 1)))], axis=2)
        bot = np.concatenate([SOI, SOO], axis=2)
        F = np.concatenate([top, bot], axis=1)[:, self.sel][:, :, self.sel]
        white = np.diag(np.concatenate([nu, LamO])[self.sel])
        f = (F - white[None]) * self.dt * self.sinc2[:, None, None] + white[None] * self.dt
        return f, np.concatenate([nu, LamO])[self.sel]
    def nll(self, x):
        r = self.spectrum(x)
        if r is None: return 1e15
        f, lam = r
        try:
            Ci = np.linalg.inv(f); _, ld = np.linalg.slogdet(f)
        except np.linalg.LinAlgError:
            return 1e15
        val = np.sum(ld.real) + np.sum(np.einsum("fij,fji->f", Ci, self.I).real)
        return val + 0.5 * self.T * np.sum((lam - self.rate) ** 2 / np.maximum(self.rate, 1e-9))
    def fit(self, starts=2, seed=0):
        K = self.K; rng = np.random.default_rng(seed); best = None
        mu0 = np.maximum(self.rate[:K] / self.pi0, 1e-3)
        for s in range(starts):
            A0 = np.full((K, K), 0.15) * np.exp(0.3 * rng.normal(size=(K, K)))
            x0 = np.concatenate([np.log(A0).ravel(), np.log(mu0), np.full(self.nband, np.log(0.05))])
            r = minimize(self.nll, x0, method="L-BFGS-B", options={"maxiter": 4000, "maxfun": 80000})
            if best is None or r.fun < best.fun: best = r
        self.best = best; return self.unpack(best.x)
