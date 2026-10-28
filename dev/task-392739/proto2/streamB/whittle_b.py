"""Stream B comparator: Whittle (frequency-domain Gaussian) fit of the DETECTED cases' cross-spectra.
Complete process = 2K-type linear Hawkes over (age, detected), B = kron(D, A); observed = detected block.
Options: frequencies below w_c (rad/day) can be excluded; an optional slow-level nuisance
S_L(v) = a / (1 + (v tau)^2) * |H nu|^2 term (tau >= tau_min) is fitted on the frequencies used."""
import numpy as np
from scipy.optimize import minimize

def counts(tim, typ, K, T, dt):
    n = int(round(T / dt)); N = np.zeros((n, K))
    np.add.at(N, (np.minimum((tim / dt).astype(int), n - 1), typ), 1); return N

class Whittle:
    def __init__(self, tim, typ, K, T, pi0, pi1, gshape, gmean, dt=0.25, w_c=0.0, level=False, tau_min=30.0,
                 fixed_D=None):
        self.K = K; N = counts(tim, typ, K, T, dt); n = len(N); self.n = n; self.T = T; self.dt = dt
        d = np.fft.rfft(N - N.mean(0), axis=0)[1:]
        w = 2 * np.pi * np.arange(1, len(d) + 1) / n; v = w / dt
        keep = v >= w_c
        self.d = d[keep]; self.v = v[keep]; w = w[keep]
        self.I = np.einsum("fi,fj->fij", self.d, self.d.conj()) / n
        self.gh = (1 + 1j * self.v * gmean / gshape) ** (-gshape)
        self.sinc2 = np.sinc(w / (2 * np.pi)) ** 2
        pt = pi1 + (1 - pi1) * pi0
        self.Dm = np.array([[1 - pi0, 1 - pt], [pi0, pt]]) if fixed_D is None else fixed_D
        self.pi0 = pi0 if fixed_D is None else fixed_D[1, 0]
        self.rate = N.mean(0) / dt; self.level = level; self.tau_min = tau_min
        self.nf = len(self.v)
    def unpack(self, x):
        K = self.K; A = np.exp(x[:K * K]).reshape(K, K); mu = np.exp(x[K * K:K * K + K])
        if self.level:
            a = np.exp(x[K * K + K]); tau = self.tau_min + np.exp(x[K * K + K + 1])
        else:
            a, tau = 0.0, 1.0
        return A, mu, a, tau
    def spectrum(self, x):
        K = self.K; A, mu, a, tau = self.unpack(x)
        B = np.kron(self.Dm, A); nu = np.concatenate([mu * (1 - self.pi0), mu * self.pi0])
        if max(abs(np.linalg.eigvals(B))) >= 0.995: return None
        Lam = np.linalg.solve(np.eye(2 * K) - B, nu)
        H = np.linalg.inv(np.eye(2 * K)[None] - B[None] * self.gh[:, None, None])
        Hs = H[:, K:, :]
        F = np.einsum("fik,k,fjk->fij", Hs, Lam, Hs.conj())
        if self.level:
            hn = Hs @ nu; S = a / (1 + (self.v * tau) ** 2)
            F = F + S[:, None, None] * np.einsum("fi,fj->fij", hn, hn.conj())
        white = np.diag(Lam[K:])
        f = (F - white[None]) * self.dt * self.sinc2[:, None, None] + white[None] * self.dt
        return f, Lam
    def nll(self, x):
        r = self.spectrum(x)
        if r is None: return 1e15
        f, Lam = r
        try:
            Ci = np.linalg.inv(f); _, ld = np.linalg.slogdet(f)
        except np.linalg.LinAlgError:
            return 1e15
        val = np.sum(ld.real) + np.sum(np.einsum("fij,fji->f", Ci, self.I).real)
        # detected mean rates: Gaussian penalty with Poisson-scale variance rate / T
        return val + 0.5 * self.T * np.sum((Lam[self.K:] - self.rate) ** 2 / self.rate)
    def fit(self, starts=3, seed=0, x0=None):
        K = self.K; rng = np.random.default_rng(seed); best = None
        for s in range(starts):
            A0 = np.full((K, K), 0.15) * np.exp(0.3 * rng.normal(size=(K, K)))
            xs = np.concatenate([np.log(A0).ravel(), np.log(self.rate / max(self.pi0, 1e-3) * 0.5)]
                                + ([[np.log(0.3), np.log(30.0)]] if self.level else []))
            if x0 is not None and s == 0: xs = x0
            r = minimize(self.nll, xs, method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 100000})
            if best is None or r.fun < best.fun: best = r
        self.best = best
        return self.unpack(best.x)
