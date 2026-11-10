"""Analytic probe: P(cascade of an exogenous decision trades all 3 months) under joint leg compositions
vs shortcuts (iid instrument draws with the same marginals and size law; plain Hawkes Poisson offspring)."""
import itertools
import numpy as np
D = 3
NM = 12

def comp_law(spec, i):
    """dict composition (n0,n1,n2) of FURTHER trades -> prob, for primary on i (includes single)."""
    p_single, types = spec["p_single"], spec["types"]
    law = {(0, 0, 0): p_single}
    for kind, w, extra in types:
        # extra: pmf over number of extra same-month slices (list)
        for m, pm in enumerate(extra):
            v = [0, 0, 0]
            if kind == "out":
                v[i] += m + 1 if False else m  # m >= 1 enforced by pmf
            elif kind.startswith("cal"):
                j = spec["cal_target"][i]; v[j] += 1; v[i] += m
            elif kind == "fly":
                for k in range(D):
                    if k != i: v[k] += 1
                v[spec["mid"]] += spec.get("fly_mid_extra", 0) if spec["mid"] != i else 0
                v[i] += m
            key = tuple(v)
            law[key] = law.get(key, 0.0) + (1 - p_single) * w * pm
    s = sum(law.values()); assert abs(s - 1) < 1e-9, s
    return law

def phi(law, h):
    return sum(p * np.prod([h[k] ** n[k] for k in range(D)]) for n, p in law.items())

def avoid(B, laws, S, iters=400):
    """H[x] = P(subtree of an x-trade (x not in S, excl. itself) avoids S); E[y]=P(decision on y + subtree avoids S)."""
    H = np.ones(D)
    for _ in range(iters):
        hS = np.array([0.0 if k in S else H[k] for k in range(D)])
        E = np.array([0.0 if y in S else H[y] * phi(laws[y], hS) for y in range(D)])
        H = np.exp(-(B * (1 - E)[:, None]).sum(0))
    return E

def spill(B, laws):
    out = []
    for i in range(D):
        j, k = [x for x in range(D) if x != i]
        Ej = avoid(B, laws, {j})[i]; Ek = avoid(B, laws, {k})[i]; Ejk = avoid(B, laws, {j, k})[i]
        out.append(1 - Ej - Ek + Ejk)
    return np.array(out)

def iid_laws(laws):
    """same law of the total number n and same mean composition, instruments iid given n."""
    out = []
    for i, law in enumerate(laws):
        pn = {}; mc = np.zeros(D); tot = 0.0
        for v, p in law.items():
            n = sum(v); pn[n] = pn.get(n, 0) + p
            if n: mc += p * np.asarray(v); tot += p * n
        q = mc / tot
        nl = {}
        for n, p in pn.items():
            for v in itertools.product(range(n + 1), repeat=D):
                if sum(v) != n: continue
                from math import factorial
                coef = factorial(n) / np.prod([factorial(x) for x in v])
                nl[v] = nl.get(v, 0) + p * coef * np.prod([q[k] ** v[k] for k in range(D)])
        out.append(nl)
    return out

def poisson_hawkes_laws(laws, B):
    """Plain Hawkes view: each trade has Poisson offspring; followers become Poisson(mean composition) children of
    the primary (approximated as: decision = 1 trade, offspring per trade += M share)."""
    return None

def trade_A(B, laws):
    M = np.zeros((D, D))
    for i, law in enumerate(laws):
        for v, p in law.items():
            M[:, i] += p * np.asarray(v)
    return (np.eye(D) + M) @ B, M

def geom(mean, nmax=NM):
    q = 1 / mean; n = np.arange(1, nmax + 1); pm = q * (1 - q) ** (n - 1); pm /= pm.sum()
    return np.r_[0, pm]

def fixed(lo, hi):
    pm = np.zeros(hi + 1); pm[lo:hi + 1] = 1 / (hi - lo + 1); return pm

def zero_geom(p0, mean):
    """m >= 0 extra slices: P(0)=p0 else geom(mean)."""
    g = geom(mean); g[0] = 0; return np.r_[p0, (1 - p0) * g[1:]]

specs = {
 "s1": dict(B=np.array([[.25,.07,.03],[.07,.22,.07],[.03,.07,.20]]), p_single=.72, cal_target=[1,0,1], mid=1,
            types=[("out", .55, geom(3.0)), ("cal", .30, zero_geom(.7, 2)), ("fly", .15, zero_geom(.8, 2))]),
 "s2": dict(B=np.array([[.30,.05,.00],[.05,.28,.05],[.00,.05,.30]]), p_single=.75, cal_target=[1,2,1], mid=1,
            types=[("out", .5, fixed(1,6)), ("cal", .3, zero_geom(.6, 2)), ("fly", .2, zero_geom(.9, 2))]),
 "s3": dict(B=np.array([[.18,.10,.04],[.10,.15,.10],[.04,.10,.18]]), p_single=.70, cal_target=[1,0,1], mid=1,
            types=[("out", .65, geom(2.5)), ("cal", .25, zero_geom(.8, 2)), ("fly", .10, zero_geom(1., 2))]),
 "s4": dict(B=np.array([[.35,.04,.02],[.04,.30,.04],[.02,.04,.35]]), p_single=.78, cal_target=[2,2,0], mid=1,
            types=[("out", .6, geom(3.5)), ("cal", .25, zero_geom(.7, 2)), ("fly", .15, zero_geom(.8, 2))]),
}
for name, sp in specs.items():
    laws = [comp_law(sp, i) for i in range(D)]
    A, M = trade_A(sp["B"], laws)
    rho = max(abs(np.linalg.eigvals(A)))
    tru = spill(sp["B"], laws)
    iid = spill(sp["B"], iid_laws(laws))
    own = np.array([sum(p for v, p in laws[i].items() if all(v[k] > 0 for k in range(D) if k != i)) for i in range(D)])
    # pairwise-independence attractor: P(all) ~ P(reach j) P(reach k)
    pw = []
    for i in range(D):
        j, k = [x for x in range(D) if x != i]
        pw.append((1 - avoid(sp["B"], laws, {j})[i]) * (1 - avoid(sp["B"], laws, {k})[i]))
    print(f"{name}: rho(A)={rho:.3f} S_true={np.round(tru,3)} iid={np.round(iid,3)} own_fly={np.round(own,3)} "
          f"pairwise_indep={np.round(pw,3)}  burst_share_follow={np.round(M.sum(0),2)}")
