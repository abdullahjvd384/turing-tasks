"""High-precision exact distribution of the largest eigenvalue for real (beta = 1) Wishart and MANOVA
(Roy's largest root), via de Bruijn's Pfaffian identity. mpmath only (truth environment).

Ordered eigenvalues l_1 < ... < l_p on (lo, hi) with joint density  c * prod w(l_i) * prod_{i<j} (l_j - l_i).
With phi_i(t) = t^(i-1) w(t) (Vandermonde rows), de Bruijn (1955):
    int_{lo < l_1 < ... < l_p < x} det[phi_i(l_j)] dl = Pf(A(x)),
    A_ij(x) = int_lo^x int_lo^x sign(v - u) phi_i(u) phi_j(v) du dv = int_lo^x [g_i(v) phi_j(v) - g_j(v) phi_i(v)] dv,
    g_i(v) = int_lo^v phi_i,  and for odd p the matrix is bordered with A_{i,p+1} = g_i(x).
So P(l_max <= x) = Pf(A(x)) / Pf(A(hi)) = sqrt(det A(x) / det A(hi))   (both Pfaffians positive).

Ensembles:
  wishart  W_p(n, I):            w(t) = t^alpha e^{-t/2} on (0, inf), alpha = (n - p - 1)/2
  manova   theta = eig((H+E)^{-1} H), H ~ W_p(m, I), E ~ W_p(n, I):
                                 w(t) = t^a (1-t)^b on (0, 1),   a = (m - p - 1)/2, b = (n - p - 1)/2   (m, n >= p)
"""
import mpmath as mp

mp.mp.dps = 60


def _g_wishart(i, alpha):
    s = alpha + i                               # g_i(v) = int_0^v t^(s-1) e^{-t/2} dt = 2^s * gamma_lower(s, v/2)
    return lambda v: mp.power(2, s) * mp.gammainc(s, 0, v / 2)


def _phi_wishart(i, alpha):
    return lambda t: mp.power(t, alpha + i - 1) * mp.exp(-t / 2)


def _g_manova(i, a, b):
    return lambda v: mp.betainc(a + i, b + 1, 0, v)   # int_0^v t^(a+i-1) (1-t)^b dt


def _phi_manova(i, a, b):
    return lambda t: mp.power(t, a + i - 1) * mp.power(1 - t, b)


def _matrix(p, x, g, phi, lo):
    size = p + (p % 2)
    A = mp.zeros(size, size)
    for i in range(1, p + 1):
        for j in range(i + 1, p + 1):
            gi, gj, fi, fj = g(i), g(j), phi(i), phi(j)
            val = mp.quad(lambda v: gi(v) * fj(v) - gj(v) * fi(v), [lo, x] if x != mp.inf else [lo, mp.inf])
            A[i - 1, j - 1] = val
            A[j - 1, i - 1] = -val
    if p % 2:
        for i in range(1, p + 1):
            val = g(i)(x) if x != mp.inf else g(i)(mp.inf)
            A[i - 1, p] = val
            A[p, i - 1] = -val
    return A


def cdf(ensemble, p, x, **kw):
    """P(largest eigenvalue <= x) to ~dps digits."""
    x = mp.mpf(x)
    if ensemble == "wishart":
        alpha = mp.mpf(kw["n"] - p - 1) / 2
        g = lambda i: _g_wishart(i, alpha)
        phi = lambda i: _phi_wishart(i, alpha)
        lo, hi = mp.mpf(0), mp.inf
    else:
        a, b = mp.mpf(kw["m"] - p - 1) / 2, mp.mpf(kw["n"] - p - 1) / 2
        g = lambda i: _g_manova(i, a, b)
        phi = lambda i: _phi_manova(i, a, b)
        lo, hi = mp.mpf(0), mp.mpf(1)
    dx = mp.det(_matrix(p, x, g, phi, lo))
    dh = mp.det(_matrix(p, hi, g, phi, lo))
    return mp.sqrt(dx / dh)


def tail(ensemble, p, x, **kw):
    return 1 - cdf(ensemble, p, x, **kw)


# ----------------------------------------------------------------------------- independent checks
def tail_p1(ensemble, x, **kw):
    """p = 1: Wishart = chi-square(n); MANOVA = Beta(m/2, n/2)."""
    if ensemble == "wishart":
        return mp.gammainc(mp.mpf(kw["n"]) / 2, mp.mpf(x) / 2, mp.inf, regularized=True)
    return 1 - mp.betainc(mp.mpf(kw["m"]) / 2, mp.mpf(kw["n"]) / 2, 0, x, regularized=True)


def tail_p2_direct(ensemble, x, **kw):
    """p = 2: direct 2-D integration of the joint eigenvalue density (no Pfaffian)."""
    if ensemble == "wishart":
        alpha = mp.mpf(kw["n"] - 3) / 2
        w = lambda t: mp.power(t, alpha) * mp.exp(-t / 2)
        lo, hi = 0, mp.inf
    else:
        a, b = mp.mpf(kw["m"] - 3) / 2, mp.mpf(kw["n"] - 3) / 2
        w = lambda t: mp.power(t, a) * mp.power(1 - t, b)
        lo, hi = 0, 1
    dens = lambda u, v: w(u) * w(v) * (v - u)
    inner = lambda v, upper: mp.quad(lambda u: dens(u, v), [lo, v])
    total = mp.quad(lambda v: inner(v, hi), [lo, hi])
    upper_region = mp.quad(lambda v: inner(v, hi), [x, hi])      # l_max > x  <=>  v (= l_2) > x
    return upper_region / total
