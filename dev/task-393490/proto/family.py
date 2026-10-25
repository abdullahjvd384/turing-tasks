"""Family generator draft (becomes tests/generate_data.py).

U_c(q) = soft-min of parabolic wells + Gaussian bumps  (free energy at the reference tilt f_c, kT)
G(q)   = U_c(q) + f_c q                                 (zero-force free-energy profile, kT)
log D  = log D0 + a1 tanh((q - c1) / w1) + a2 exp(-(q - c2)^2 / (2 w2^2))
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from numba import njit

KT = 4.11
L = 12.0
NQ = 120001                                   # quadrature grid for the truth (h = 1e-4 nm)


def G_of(spec):
    mus = np.array([w[0] for w in spec["wells"]]); kap = np.array([w[1] for w in spec["wells"]])
    E = np.array([w[2] for w in spec["wells"]])
    bumps = spec.get("bumps", [])
    fc = spec["fc"]

    def G(q):
        q0 = np.asarray(q, float); q = np.atleast_1d(q0)
        z = -(0.5 * kap[:, None] * (q[None, :] - mus[:, None]) ** 2 + E[:, None])
        zm = z.max(axis=0)
        g = -(zm + np.log(np.exp(z - zm).sum(axis=0)))
        for c, h, w in bumps:
            g = g + h * np.exp(-0.5 * ((q - c) / w) ** 2)
        return (g + fc * q).reshape(q0.shape)
    return G


def D_of(spec):
    d = spec["D"]

    def D(q):
        q = np.asarray(q, float)
        ld = np.log(d["D0"]) + d.get("a1", 0.0) * np.tanh((q - d.get("c1", 6.0)) / d.get("w1", 1.0))
        ld = ld + d.get("a2", 0.0) * np.exp(-0.5 * ((q - d.get("c2", 6.0)) / d.get("w2", 1.0)) ** 2)
        return np.exp(ld)
    return D


def mfpt(G, D, F, qs, qe, n=NQ):
    """Exact MFPT (ms) from qs to qe on [0, L] with a reflecting end at 0, by the integral formula."""
    x = np.linspace(0.0, L, n)
    U = G(x) - F / KT * x
    U = U - U.min()
    h = x[1] - x[0]
    inner = np.concatenate([[0.0], np.cumsum(0.5 * (np.exp(-U[1:]) + np.exp(-U[:-1])) * h)])
    y = np.exp(U) / D(x) * inner
    m = (x >= qs - 1e-12) & (x <= qe + 1e-12)
    return float(np.sum(0.5 * (y[m][1:] + y[m][:-1]) * h))


def check_bounds(G, D):
    x = np.linspace(0.0, L, 24001)
    g2 = np.gradient(np.gradient(G(x), x), x)[5:-5]
    d = D(x)
    dl = np.gradient(np.log(d), x)
    return dict(max_abs_G2=float(np.abs(g2).max()), D_min=float(d.min()), D_max=float(d.max()),
                max_abs_dlogD=float(np.abs(dl).max()))


@njit(cache=False)
def _simulate(nframes, sub, dt, hx, ag, bg, s, q0, seed):
    np.random.seed(seed)
    out = np.empty(nframes)
    n = ag.shape[0]
    top = hx * (n - 1)
    q = q0
    sq = np.sqrt(dt)
    for k in range(nframes):
        acc = 0.5 * q
        for m in range(sub):
            u = q / hx
            i = int(u)
            if i >= n - 1:
                i = n - 2
            fr = u - i
            a = ag[i] * (1 - fr) + ag[i + 1] * fr
            b = bg[i] * (1 - fr) + bg[i + 1] * fr
            q = q + a * dt + b * sq * np.random.randn()
            if q < 0.0:
                q = -q
            if q > top:
                q = 2 * top - q
            if m < sub - 1:
                acc += q
        acc += 0.5 * q
        out[k] = acc / sub + s * np.random.randn()
    return out


def simulate_trace(G, D, F, nframes, s, seed, sub=1000, frame_ms=1.0):
    x = np.linspace(0.0, L, 24001)
    U = G(x) - F / KT * x
    d = D(x)
    a = -d * np.gradient(U, x) + np.gradient(d, x)
    b = np.sqrt(2 * d)
    rng = np.random.default_rng(seed)
    p = np.exp(-(U - U.min())); p /= p.sum()
    q0 = float(rng.choice(x, p=p))
    return _simulate(nframes, sub, frame_ms / sub, x[1] - x[0], a, b, s, q0, seed)
