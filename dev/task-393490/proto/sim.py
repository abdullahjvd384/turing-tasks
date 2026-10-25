"""Prototype generator: overdamped diffusion on [0, L] in G(q) - f q with position-dependent D(q),
frames = exposure average over the whole frame interval + Gaussian noise. Truth = MFPT integral."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from numba import njit

KT = 4.11  # pN nm
L = 12.0


def make_case(name):
    """Return G(q) (kT) and D(q) (nm^2/ms) as callables on arrays, plus the forces."""
    if name == "A":  # broad barrier, D low in folded region
        c, w, H = 6.0, 3.0, 4.0
        def Uc(q):
            z = (q - c) / w
            return H * (z * z - 1.0) ** 2 * (1 + 0.0 * z) - 0.0
        def G(q):
            return Uc(q) + 2.0 * q  # f_c = 2 /nm -> F_c = 8.22 pN
        def D(q):
            return 0.25 + 0.75 / (1 + np.exp(-(q - 6.0) / 0.8))
        Fc = 2.0 * KT
    elif name == "B":  # flat-topped barrier with shoulder
        def G(q):
            g = 3.2 * (q - 3.0) ** 2 / (1 + 0.25 * (q - 3.0) ** 2)  # soft folded well
            g = np.minimum(g, 0) + g
            u = 0.6 * (q - 9.0) ** 2 - 0.5
            return -np.log(np.exp(-g) + np.exp(-(u + 2.2 * (9.0 - 3.0)) + 0.0) + 1e-300) + 0.0
        def D(q):
            return 1.0 - 0.6 * np.exp(-0.5 * ((q - 6.0) / 1.2) ** 2)
        Fc = 2.2 * KT
    elif name == "C":  # three states, soft-min of parabolas; rate-limiting barrier switches with force
        fc = 2.0
        mus, kap, E = np.array([2.5, 6.0, 9.5]), np.array([3.0, 2.5, 2.0]), np.array([0.0, 1.0, 0.0])
        def G(q):
            q0 = np.asarray(q, float); q = np.atleast_1d(q0)
            z = -(0.5 * kap[:, None] * (q[None, :] - mus[:, None]) ** 2 + E[:, None])
            zm = z.max(axis=0)
            return (-(zm + np.log(np.exp(z - zm).sum(axis=0))) + fc * q).reshape(q0.shape)
        def D(q):
            return 0.25 + 0.75 / (1 + np.exp(-(q - 6.0) / 0.7))
        Fc = fc * KT
    else:
        raise ValueError(name)
    return G, D, Fc


def grid_funcs(G, D, n=24001):
    x = np.linspace(0.0, L, n)
    g = G(x)
    d = D(x)
    return x, g, d


@njit(cache=False)
def _simulate(nframes, ntraj, sub, dt, xg, ag, bg, s, q0s, seed):
    np.random.seed(seed)
    out = np.empty((ntraj, nframes))
    hx = xg[1] - xg[0]
    n = xg.shape[0]
    for t in range(ntraj):
        q = q0s[t]
        for k in range(nframes):
            acc = 0.0
            for m in range(sub):
                # linear interpolation of drift and diffusion amplitude
                u = q / hx
                i = int(u)
                if i >= n - 1:
                    i = n - 2
                fr = u - i
                a = ag[i] * (1 - fr) + ag[i + 1] * fr
                b = bg[i] * (1 - fr) + bg[i + 1] * fr
                qn = q + a * dt + b * np.sqrt(dt) * np.random.randn()
                if qn < 0.0:
                    qn = -qn
                if qn > xg[n - 1]:
                    qn = 2 * xg[n - 1] - qn
                acc += 0.5 * (q + qn)
                q = qn
            out[t, k] = acc / sub + s * np.random.randn()
    return out


def simulate(G, D, F, nframes, ntraj, s, seed, sub=200, dt_frame=1.0):
    x, g, d = grid_funcs(G, D)
    f = F / KT
    U = g - f * x
    dU = np.gradient(U, x)
    dD = np.gradient(d, x)
    a = d * (-dU) + dD
    b = np.sqrt(2 * d)
    rng = np.random.default_rng(seed + 1)
    p = np.exp(-(U - U.min()))
    p /= p.sum()
    q0s = rng.choice(x, size=ntraj, p=p)
    return _simulate(nframes, ntraj, sub, dt_frame / sub, x, a, b, s, q0s, seed)


def mfpt(G, D, F, qs, qe, n=24001):
    x = np.linspace(0.0, L, n)
    U = G(x) - F / KT * x
    U = U - U.min()
    d = D(x)
    h = x[1] - x[0]
    inner = np.concatenate([[0.0], np.cumsum(0.5 * (np.exp(-U[1:]) + np.exp(-U[:-1])) * h)])
    integrand = np.exp(U) / d * inner
    m = (x >= qs) & (x <= qe)
    xx, yy = x[m], integrand[m]
    return float(np.sum(0.5 * (yy[1:] + yy[:-1]) * np.diff(xx)))


if __name__ == "__main__":
    import sys, json
    name = sys.argv[1]
    G, D, Fc = make_case(name)
    forces = [Fc - 0.6, Fc, Fc + 0.6]
    outdir = os.path.join(os.path.dirname(__file__), f"data_{name}")
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for fi, F in enumerate(forces):
        y = simulate(G, D, F, 15000, 4, 0.5, seed=100 + fi)
        np.save(os.path.join(outdir, f"y_{fi}.npy"), y)
    QS, QE = (2.5, 9.5) if name == "C" else (3.0, 9.0)
    truth = {}
    for F in [Fc - 2.0, Fc - 0.6, Fc, Fc + 0.6, Fc + 2.0]:
        truth[f"{F:.3f}"] = np.log10(mfpt(G, D, F, QS, QE))
    json.dump({"forces": forces, "truth_log10_mfpt": truth}, open(os.path.join(outdir, "meta.json"), "w"), indent=1)
    print(json.dumps(truth, indent=1))
