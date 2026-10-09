"""The 'competent float64' route: the same de Bruijn Pfaffian identity, but in double precision with
scipy (gammainc / betainc + adaptive quad + determinant). Tail = 1 - sqrt(det A(x)/det A(hi))."""
import numpy as np
from scipy.integrate import quad
from scipy.special import betainc, beta as B, gamma as G, gammainc


def _funcs(ensemble, p, kw):
    if ensemble == "wishart":
        al = (kw["n"] - p - 1) / 2
        g = lambda i: (lambda v: 2 ** (al + i) * G(al + i) * gammainc(al + i, v / 2))
        phi = lambda i: (lambda t: t ** (al + i - 1) * np.exp(-t / 2))
        return g, phi, 0.0, np.inf
    a, b = (kw["m"] - p - 1) / 2, (kw["n"] - p - 1) / 2
    g = lambda i: (lambda v: B(a + i, b + 1) * betainc(a + i, b + 1, v))
    phi = lambda i: (lambda t: t ** (a + i - 1) * (1 - t) ** b)
    return g, phi, 0.0, 1.0


def _mat(p, x, g, phi, lo):
    size = p + (p % 2)
    A = np.zeros((size, size))
    for i in range(1, p + 1):
        for j in range(i + 1, p + 1):
            gi, gj, fi, fj = g(i), g(j), phi(i), phi(j)
            val = quad(lambda v: gi(v) * fj(v) - gj(v) * fi(v), lo, x, limit=400, epsabs=0, epsrel=1e-13)[0]
            A[i - 1, j - 1], A[j - 1, i - 1] = val, -val
    if p % 2:
        for i in range(1, p + 1):
            A[i - 1, p] = g(i)(x if np.isfinite(x) else 1e300)
            A[p, i - 1] = -A[i - 1, p]
    return A


def tail(ensemble, p, x, **kw):
    g, phi, lo, hi = _funcs(ensemble, p, kw)
    sx, lx = np.linalg.slogdet(_mat(p, x, g, phi, lo))
    sh, lh = np.linalg.slogdet(_mat(p, hi, g, phi, lo))
    return 1.0 - np.exp(0.5 * (lx - lh))
