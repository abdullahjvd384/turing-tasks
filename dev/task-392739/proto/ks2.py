import numpy as np
from scipy import stats, optimize
from negent import base_density, x, dx
def cdf_of(kind, par, b):
    f, atoms = base_density(kind, par)
    a = np.sqrt(1 - b * b)
    F = np.zeros_like(x)
    if f is not None:
        fa = np.interp(x / a, x, f) / a
        if b > 0:
            k = stats.norm(scale=b).pdf(x)
            fa = np.real(np.fft.ifft(np.fft.fft(fa) * np.fft.fft(np.fft.ifftshift(k)))) * dx
        F += np.cumsum(fa) * dx
    for v, p in atoms:
        F += p * (stats.norm(a * v, b).cdf(x) if b > 0 else (x >= a * v))
    return F
def ks(F):
    Fm = np.concatenate([[0], F[:-1]])
    def f(p):
        G = stats.norm(p[0], np.exp(p[1])).cdf(x)
        return max(np.max(np.abs(F - G)), np.max(np.abs(Fm - G)))
    return min(optimize.minimize(f, [m, l], method="Nelder-Mead", options={"xatol":1e-7,"fatol":1e-8}).fun
               for m in (-0.2, 0, 0.2) for l in (-0.3, 0, 0.2))
worst = {"gamma": [{"k": 4.0}, {"k": 1.0}], "sparse": [{"q": 0.3}, {"q": 0.1}], "impulsive": [{"q": 0.3, "nu": 6.0}, {"q": 0.1, "nu": 4.5}]}
for kind in ("bpsk", "pam4", "uniform", "arcsine", "laplace", "sparse", "impulsive", "gamma", "ternary0", "skew0"):
    for par in worst.get(kind, [{}]):
        bs = (0.0, 0.35) if kind in ("bpsk", "pam4", "ternary0", "skew0", "sparse", "impulsive") else (0.0,)
        print(kind, par, " ".join(f"b={b}: KS={ks(cdf_of(kind, par, b)):.4f}" for b in bs), flush=True)
