import numpy as np
from scipy.optimize import minimize_scalar, minimize
from scipy.stats import norm
import engine as E


def _normal_p(off, mean, sd):
    p = norm.pdf(off, mean, max(sd, 1e-3))
    p = p + 1e-300
    return p / p.sum()


def fit(x, comps, delta=0.1, n_iter=400, tol=1e-4, xi0=0.15, span=2.6, verbose=False, fix_xi=None):
    """comps: list (1..3) of dict(K=, r=, kind='free'|'normal', q=, sd=).
    Component 0 carries the absolute level. Returns dict."""
    x = np.asarray(x, float)
    n = x.size
    C = len(comps)
    Ks = [c["K"] for c in comps] + [1] * (3 - C)
    rs = [c.get("r", 1) for c in comps] + [1] * (3 - C)
    centre = np.log(np.median(x) / np.log(2.0))
    # offsets of each component (log units)
    offs = []
    for c in range(3):
        o = rs[c] * delta * (np.arange(Ks[c]) - (Ks[c] - 1) / 2.0)
        offs.append(o)
    M = sum(rs[c] * (Ks[c] - 1) for c in range(3)) + 1
    base = centre + sum(o[0] for o in offs)
    lev = base + delta * np.arange(M)
    ps, qs, kinds, par = [], [], [], []
    for c in range(3):
        if c < C:
            sd = comps[c].get("sd", 0.4)
            ps.append(_normal_p(offs[c], 0.0, sd))
            qs.append(comps[c].get("q", 0.8))
            kinds.append(comps[c].get("kind", "free"))
            par.append([0.0, sd])
        else:
            ps.append(np.ones(1))
            qs.append(1.0)
            kinds.append("none")
            par.append([0.0, 0.0])
    xi = xi0 if fix_xi is None else fix_xi
    ll_old = -np.inf
    hist = []
    for it in range(n_iter):
        LE = E.emis_table(x, lev, xi)
        ll, G, N1, N2, N3, S = E.fb(LE, Ks[0], Ks[1], Ks[2], rs[0], rs[1], rs[2],
                                    qs[0], qs[1], qs[2], ps[0], ps[1], ps[2])
        hist.append((ll, xi))
        if verbose and it % 20 == 0:
            print(it, round(ll, 3), round(xi, 4), [round(q, 4) for q in qs[:C]], flush=True)
        if it > 5 and abs(ll - ll_old) < tol:
            break
        ll_old = ll
        Ns = [N1, N2, N3]
        for c in range(C):
            if not comps[c].get("fix_q", False):
                qs[c] = min(max(S[c] / (n - 1), 1e-4), 1 - 1e-5)
            w = Ns[c] / Ns[c].sum()
            if kinds[c] == "free":
                ps[c] = np.maximum(w, 1e-300)
                ps[c] /= ps[c].sum()
            else:
                mean = float((w * offs[c]).sum()) if c == 0 else 0.0
                sd = float(np.sqrt((w * (offs[c] - mean) ** 2).sum()))
                par[c] = [mean, sd]
                ps[c] = _normal_p(offs[c], mean, sd)
        if fix_xi is None:
            r = minimize_scalar(lambda v: -E.q_xi(x, lev, G, v), bounds=(max(1e-3, xi - 0.05), xi + 0.05),
                                method="bounded", options={"xatol": 1e-5})
            xi = float(r.x)
    k = 1
    for c in range(C):
        k += 1 + (2 if kinds[c] == "normal" else int((ps[c] > 1e-4).sum()) - 1)
    return dict(xi=xi, ll=ll, q=qs[:C], p=ps[:C], offs=offs[:C], par=par[:C], iters=it + 1, k=k,
                bic=-2 * ll + k * np.log(n), lev=lev)


# ---------------- crude / default estimators -----------------

def gpd_mle(y):
    """MLE of GPD(xi, sigma) for exceedances y>0; returns xi."""
    y = np.asarray(y, float)

    def nll(th):
        xi, ls = th
        s = np.exp(ls)
        if xi < 1e-6:
            return y.size * ls + (y / s).sum()
        z = 1 + xi * y / s
        if np.any(z <= 0):
            return 1e300
        return y.size * ls + (1 / xi + 1) * np.log(z).sum()
    best = None
    for x0 in ((0.1, np.log(y.mean())), (0.3, np.log(y.mean()))):
        r = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0])


def pot(x, qlev):
    u = np.quantile(x, qlev)
    return gpd_mle(x[x > u] - u)


def pair_ratio(x, delta=0.05, span=6.0, step=2):
    """Scale-invariant likelihood of disjoint blocks of 2 (flat prior on log s)."""
    a = x[0:-1:step]
    b = x[1::step]
    m = min(a.size, b.size)
    a, b = a[:m], b[:m]
    u = np.arange(-span, span + 1e-9, delta)  # log(s) relative to log of the pair's geometric mean

    gm = 0.5 * (np.log(a) + np.log(b))
    la = (np.log(a) - gm)[:, None] - u[None, :]
    lb = (np.log(b) - gm)[:, None] - u[None, :]
    ea, eb = np.exp(la), np.exp(lb)

    def nll(xi):
        c = 1 / xi + 1
        lf = -2 * u[None, :] - c * (np.log1p(xi * ea) + np.log1p(xi * eb))
        mx = lf.max(axis=1)
        return -(mx + np.log(np.exp(lf - mx[:, None]).sum(axis=1))).sum()
    r = minimize_scalar(nll, bounds=(1e-3, 0.8), method="bounded", options={"xatol": 1e-5})
    return float(r.x)
