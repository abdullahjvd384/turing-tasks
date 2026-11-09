"""Kill-fast prototype generator for #404404 (episode urgency inherited down the response chain).

Three species, one recorder, 30 days. Exogenous calls: Cox process L_i(t) m_i s_i(hour); every exogenous call opens an
episode with urgency nu ~ F (mean 1, support [0, nu_max]); with probability pcm the stimulus co-evokes further calls within
[0.01, 2] s; every call of the episode (exogenous, co-evoked, every response descending from them) has the episode's nu and
evokes Poisson(nu A[i, j]) responses of species i at truncated-Lomax delays (support 600 s).

usage: python gen.py OUT_DIR SPEC [SEED_OFFSET]      (writes calls.csv, record.csv, truth.json, latent.npz)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

NSP = 3
DAY = 86400.0
import os
HORIZON = float(os.environ.get("GEN_DAYS", "30")) * DAY
RATE_MULT = float(os.environ.get("GEN_RATE_MULT", "1"))
SUPPORT = 600.0
CO_LO, CO_HI = 0.01, 2.0
WARM = 3 * 3600.0


def mix(d):
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


BENCH = {
    "b1": dict(seed=101, A=[[.22, .06, .04], [.06, .20, .06], [.04, .08, .22]], c=[4, 8, 5], g=[1.0, 1.2, .9],
               m=[.0021, .0020, .0022], amp=[.7, .5, .8], peak=[15, 16, 14], lev=("jump", .6, 2400),
               cm=dict(p=.30, n=("pois", 1.2), mix=mix(.8)), urg=("two", .25, 1.75, .5)),
    "b2": dict(seed=102, A=[[.25, .04, .03], [.05, .22, .06], [.06, .04, .24]], c=[3, 7, 12], g=[.85, 1.1, 1.3],
               m=[.0020, .0021, .0019], amp=[.5, .7, .4], peak=[16, 15, 17], lev=("logou", .55, 3000),
               cm=dict(p=.25, n=("geom", 2.0), mix=mix(.7)), urg=("beta", 2.2, 1.2)),
    "b3": dict(seed=103, A=[[.18, .10, .04], [.04, .12, .08], [.10, .06, .20]], c=[5, 3.5, 10], g=[1.05, .9, 1.25],
               m=[.0023, .0024, .0021], amp=[.9, .8, .7], peak=[14, 15, 16], lev=("semimarkov", .65, 2000),
               cm=dict(p=.35, n=("unif", 4), mix=mix(.85)), urg=("three", (.2, 1.0, 2.0), (.375, .325, .30))),
    "b4": dict(seed=104, A=[[.15, .05, .08], [.08, .15, .04], [.04, .08, .18]], c=[6, 3, 7], g=[1.0, .9, 1.1],
               m=[.0026, .0025, .0027], amp=[.6, .6, .6], peak=[15, 15, 15], lev=("jump", .55, 1600),
               cm=dict(p=.40, n=("pois", 1.0), mix=mix(.85)), urg=("two", .2, 2.0, 4 / 9)),
    "b5": dict(seed=105, A=[[.24, .07, .00], [.07, .20, .07], [.00, .09, .22]], c=[9, 2.5, 4], g=[1.3, .85, 1.0],
               m=[.0022, .0021, .0023], amp=[.3, .7, .9], peak=[12, 18, 15], lev=("logou", .6, 2000),
               cm=dict(p=.20, n=("geom", 1.8), mix=mix(.6)), urg=("lnorm", .7, 2.4)),
    "b6": dict(seed=106, A=[[.04, .26, .00], [.00, .04, .26], [.26, .00, .04]], c=[2.2, 6, 14], g=[.8, 1.05, 1.35],
               m=[.0021, .0021, .0021], amp=[.8, .8, .8], peak=[16, 16, 16], lev=("semimarkov", .7, 3600),
               cm=dict(p=.30, n=("unif", 5), mix=mix(.8)), urg=("unif", 2.0)),
}


# ---------------------------------------------------------------- urgency laws (mean 1, exact moments)
def _ln_trunc_moment(s, b, r):
    """E[X^r | X <= b], X log-normal(0, s)."""
    ph = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    return math.exp(0.5 * r * r * s * s) * ph((math.log(b) - r * s * s) / s) / ph(math.log(b) / s)


def urgency_moments(u):
    """(mean, variance, max) of the urgency law, mean 1 by construction."""
    k = u[0]
    if k == "two":
        lo, hi, ph = u[1], u[2], u[3]
        mu = ph * hi + (1 - ph) * lo
        return mu, ph * hi ** 2 + (1 - ph) * lo ** 2 - mu ** 2, hi
    if k == "three":
        v, w = np.asarray(u[1]), np.asarray(u[2])
        mu = float(w @ v)
        return mu, float(w @ v ** 2) - mu ** 2, float(v.max())
    if k == "beta":          # nu = top * Beta(a, a (top - 1)), mean 1
        top, a = u[1], u[2]
        b = a * (top - 1.0)
        return 1.0, top * top * a * b / ((a + b) ** 2 * (a + b + 1)), top
    if k == "unif":          # uniform on [0, 2]
        return 1.0, u[1] ** 2 / 12.0, u[1]
    if k == "lnorm":         # log-normal(0, s) truncated at b, rescaled to mean 1
        s, b = u[1], u[2]
        m1 = _ln_trunc_moment(s, b, 1)
        return 1.0, _ln_trunc_moment(s, b, 2) / m1 ** 2 - 1.0, b / m1
    raise ValueError(k)


def urgency_draw(rng, u, n):
    k = u[0]
    if k == "two":
        return np.where(rng.random(n) < u[3], u[2], u[1])
    if k == "three":
        return np.asarray(u[1])[rng.choice(3, n, p=u[2])]
    if k == "beta":
        top, a = u[1], u[2]
        return top * rng.beta(a, a * (top - 1.0), n)
    if k == "unif":
        return rng.uniform(0.0, u[1], n)
    if k == "lnorm":
        s, b = u[1], u[2]
        x = rng.normal(0.0, s, n)
        while (x > math.log(b)).any():
            bad = x > math.log(b)
            x[bad] = rng.normal(0.0, s, int(bad.sum()))
        return np.exp(x) / _ln_trunc_moment(s, b, 1)
    raise ValueError(k)


# ---------------------------------------------------------------- level, shape, delays
def level(rng, form, sd, tau):
    """Mean-1 piecewise-constant level on [0, HORIZON): (breakpoints, values)."""
    if form == "logou":
        dt = 10.0
        n = int((HORIZON + WARM) / dt)
        a = math.exp(-dt / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        z = rng.normal(0.0, sd * math.sqrt(1 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + z[k]
        k0 = int(WARM / dt)
        return np.arange(n - k0) * dt, np.exp(x[k0:] - 0.5 * sd * sd)
    bp = [-WARM]
    while bp[-1] < HORIZON:
        bp.append(bp[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    bp = np.asarray(bp[:-1])
    val = np.exp(sd * rng.normal(size=len(bp)) - 0.5 * sd * sd)
    k0 = np.searchsorted(bp, 0.0, side="right") - 1
    bp, val = bp[k0:].copy(), val[k0:]
    bp[0] = 0.0
    return bp, val


def daily(hour, amp, peak):
    return 1.0 + amp * np.cos(2 * np.pi * (hour - peak) / 24.0)


def lomax(rng, c, g, n):
    z = 1.0 - (1.0 + SUPPORT / c) ** (-g)
    return c * ((1.0 - rng.random(n) * z) ** (-1.0 / g) - 1.0)


def co_count(rng, law):
    k, v = law
    if k == "pois":
        return 1 + int(rng.poisson(v))
    if k == "geom":
        return int(rng.geometric(1.0 / v))
    return int(rng.integers(1, v + 1))


# ---------------------------------------------------------------- simulation
def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    t_l, s_l, cause_l, ep_l, par_l = [], [], [], [], []      # cause 0 exogenous, 1 co-evoked, 2 response
    ep_nu = []
    roots = []
    for i in range(NSP):
        bp, val = level(rng, *spec["lev"])
        top = val.max() * spec["m"][i] * RATE_MULT * (1 + spec["amp"][i])
        x = np.sort(rng.uniform(0.0, HORIZON, rng.poisson(top * HORIZON)))
        lam = val[np.searchsorted(bp, x, side="right") - 1] * spec["m"][i] * RATE_MULT * daily((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        roots.extend((float(t), i) for t in x[rng.random(len(x)) < lam / top])
    roots.sort()
    nus = urgency_draw(rng, spec["urg"], len(roots))
    cm = spec["cm"]
    for e, ((t0, i), nu) in enumerate(zip(roots, nus)):
        ep_nu.append(float(nu))
        root_idx = len(t_l)
        t_l.append(t0); s_l.append(i); cause_l.append(0); ep_l.append(e); par_l.append(-1)
        if rng.random() < cm["p"]:
            n = co_count(rng, cm["n"])
            sp = rng.choice(NSP, n, p=cm["mix"][i])
            dl = rng.uniform(CO_LO, CO_HI, n) if e % 2 else CO_LO + (CO_HI - CO_LO) * rng.beta(1.5, 3.0, n)
            for r, d in zip(sp, dl):
                if t0 + d < HORIZON:
                    t_l.append(t0 + d); s_l.append(int(r)); cause_l.append(1); ep_l.append(e); par_l.append(root_idx)
    front = list(range(len(t_l)))
    while front:
        nxt = []
        for k in front:
            j, tk, nu = s_l[k], t_l[k], ep_nu[ep_l[k]]
            for i in range(NSP):
                nc = rng.poisson(nu * A[i, j])
                if nc:
                    for d in lomax(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + d < HORIZON:
                            t_l.append(tk + d); s_l.append(i); cause_l.append(2); ep_l.append(ep_l[k]); par_l.append(k)
                            nxt.append(len(t_l) - 1)
        front = nxt
    t = np.round(np.asarray(t_l), 3)
    s = np.asarray(s_l); cause = np.asarray(cause_l); ep = np.asarray(ep_l); par = np.asarray(par_l)
    order = np.lexsort((s, t))
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    par = np.where(par[order] >= 0, inv[np.maximum(par[order], 0)], -1)
    return t[order], s[order], cause[order], ep[order], par, np.asarray(ep_nu)


def main(out, name, off=0):
    spec = BENCH[name]
    rng = np.random.default_rng(spec["seed"] + 1000 * off)
    t, s, cause, ep, par, ep_nu = simulate(spec, rng)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "record.csv", "w", newline="\n") as fh:
        fh.write(f"start,end\n0.000,{HORIZON:.3f}\n")
    with open(out / "calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        fh.writelines(f"{a:.3f},{b}\n" for a, b in zip(t, s))
    np.savez_compressed(out / "latent.npz", cause=cause, ep=ep, par=par, ep_nu=ep_nu)
    A = np.asarray(spec["A"], float)
    mu, V, top = urgency_moments(spec["urg"])
    nu_call = ep_nu[ep]
    truth = dict(name=name, offset=off, A=A.tolist(), rho=float(max(abs(np.linalg.eigvals(A)))),
                 f=[float((cause[s == i] == 2).mean()) for i in range(NSP)], V=V, mean=mu, nu_max=top,
                 n_calls=int(len(t)), n_episodes=int(len(ep_nu)),
                 callweighted_nu=float(nu_call.mean()), callweighted_V=float(nu_call.var() / nu_call.mean() ** 2),
                 parentweighted_nu=float(nu_call[par[cause == 2]].mean()),
                 max_local_branching=float(top * max(abs(np.linalg.eigvals(A)))))
    with open(out / "truth.json", "w", newline="\n") as fh:
        json.dump(truth, fh, indent=1)
    print(json.dumps({k: truth[k] for k in ("name", "n_calls", "n_episodes", "rho", "V", "f", "callweighted_nu",
                                              "parentweighted_nu", "max_local_branching")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
