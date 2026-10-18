"""Direct maximum likelihood (L-BFGS-B, exact gradient from the E-step via Fisher's identity)
for the jump-component latent-scale model."""
import numpy as np
from scipy.optimize import minimize
import engine2 as E


def _law(kind, off, par):
    """returns p (K,), dlogp (npar, K)"""
    if kind == "free":
        e = par - par.max()
        p = np.exp(e)
        p /= p.sum()
        return p, None
    if kind == "uniform":
        return np.full(off.size, 1.0 / off.size), None
    if kind == "normal":
        m, lsd = par
        sd = np.exp(lsd)
        z = (off - m) / sd
        lp = -0.5 * z * z
        p = np.exp(lp - lp.max())
        p /= p.sum()
        d1 = z / sd
        d2 = z * z
        return p, np.vstack([d1 - (p * d1).sum(), d2 - (p * d2).sum()])
    raise ValueError(kind)


class Model:
    def __init__(self, x, comps, delta=0.15):
        self.x = np.asarray(x, float)
        self.n = self.x.size
        self.C = C = len(comps)
        self.comps = comps
        self.Ks = [c["K"] for c in comps] + [1] * (3 - C)
        self.rs = [c.get("r", 1) for c in comps] + [1] * (3 - C)
        centre = np.log(np.median(self.x) / np.log(2.0))
        self.offs = [self.rs[c] * delta * (np.arange(self.Ks[c]) - (self.Ks[c] - 1) / 2.0) for c in range(3)]
        M = sum(self.rs[c] * (self.Ks[c] - 1) for c in range(3)) + 1
        self.lev = centre + sum(o[0] for o in self.offs) + delta * np.arange(M)
        self.idx = E.level_index(self.Ks[0], self.Ks[1], self.Ks[2], self.rs[0], self.rs[1], self.rs[2])
        self.kinds = [c.get("kind", "free") for c in comps]
        self.npar = [self.Ks[c] if self.kinds[c] == "free" else (0 if self.kinds[c] == "uniform" else 2) for c in range(C)]
        self.nev = 0

    def theta0(self, xi0=0.12):
        th = [xi0]
        th += [np.log(c.get("q", 0.8) / (1 - c.get("q", 0.8))) for c in self.comps]
        for c in range(self.C):
            sd = self.comps[c].get("sd", 0.4)
            if self.kinds[c] == "uniform":
                pass
            elif self.kinds[c] == "normal":
                th += [0.0, np.log(sd)]
            else:
                th += list(-0.5 * (self.offs[c] / sd) ** 2)
        return np.array(th, float)

    def unpack(self, th):
        C = self.C
        xi = float(th[0])
        qs = [float(1 / (1 + np.exp(-v))) for v in th[1:1 + C]]
        ps, dl = [], []
        pos = 1 + C
        for c in range(C):
            p, d = _law(self.kinds[c], self.offs[c], th[pos:pos + self.npar[c]])
            ps.append(np.ascontiguousarray(p))
            dl.append(d)
            pos += self.npar[c]
        return xi, qs, ps, dl

    def nll(self, th):
        self.nev += 1
        C = self.C
        xi, qs, ps, dl = self.unpack(th)
        Ks = self.Ks
        qq = qs + [1.0] * (3 - C)
        pp = ps + [np.ones(1)] * (3 - C)
        P, mxs, D1, D2 = E.emis_all(self.x, self.lev, xi)
        ll, g, h, N1, N2, N3, S = E.estep(P, mxs, D1, D2, self.idx, Ks[0], Ks[1], Ks[2],
                                         qq[0], qq[1], qq[2], pp[0], pp[1], pp[2])
        Ns = [N1, N2, N3]
        grad = np.zeros_like(th)
        if not (np.isfinite(ll) and np.isfinite(g) and np.all(np.isfinite(S))):
            return 1e12, grad
        grad[0] = g
        pos = 1 + C
        for c in range(C):
            q = qs[c]
            R = (self.n - 1) - S[c]
            grad[1 + c] = S[c] * (1 - q) - R * q          # d/d logit q
            if self.kinds[c] == "uniform":
                pass
            elif self.kinds[c] == "free":
                grad[pos:pos + Ks[c]] = Ns[c] - Ns[c].sum() * ps[c]
            else:
                grad[pos:pos + 2] = dl[c] @ Ns[c]
                if c > 0:
                    grad[pos] = 0.0                        # mean of non-level components fixed at 0
            pos += self.npar[c]
        self.last = (ll, xi)
        return -ll, -grad


def fit(x, comps, delta=0.15, xi0=0.12, theta0=None, maxiter=400, verbose=False, fix_xi=None):
    m = Model(x, comps, delta)
    th0 = m.theta0(xi0) if theta0 is None else np.array(theta0, float)
    lo = [1e-3] + [-9.0] * m.C + [-30.0] * (th0.size - 1 - m.C)
    hi = [0.9] + [11.0] * m.C + [30.0] * (th0.size - 1 - m.C)
    if fix_xi is not None:
        th0[0] = fix_xi
        lo[0] = hi[0] = fix_xi
    pos = 1 + m.C
    for c in range(m.C):
        if m.kinds[c] == "normal":
            lo[pos + 1], hi[pos + 1] = np.log(0.02), np.log(3.0)
            lo[pos], hi[pos] = (-3.0, 3.0) if c == 0 else (0.0, 0.0)
        if comps[c].get("fix_q", False):
            lo[1 + c] = hi[1 + c] = th0[1 + c]
        pos += m.npar[c]
    cb = None
    if verbose:
        def cb(xk):
            print(m.nev, round(m.last[0], 4), round(m.last[1], 5), flush=True)
    r = minimize(m.nll, th0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), callback=cb,
                 options={"maxiter": maxiter, "maxfun": 3 * maxiter, "ftol": 1e-12, "gtol": 1e-4, "maxcor": 20})
    xi, qs, ps, _ = m.unpack(r.x)
    k = 1
    for c in range(m.C):
        k += 1 + (2 if m.kinds[c] == "normal" else int((ps[c] > 1e-3).sum()) - 1)
    return dict(xi=xi, ll=-r.fun, q=qs, p=ps, offs=m.offs[:m.C], iters=m.nev, k=k,
                bic=2 * r.fun + k * np.log(m.n), theta=r.x, lev=m.lev, msg=r.message)
