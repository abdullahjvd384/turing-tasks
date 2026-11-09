"""Kill-fast prototype generator for #404404 candidate 6: finite listener pools.

As gen.py (three species, 30 days, Cox exogenous calls with a hidden level, co-evoked calls within 2 s), but:
every call has its own salience nu (i.i.d. per call, mean 1, law of the spec) and is answered by each of the
M_ij = L_i - [i == j] listening individuals of species i at most once, with probability nu q_ij, after a truncated-Lomax
delay; so the species-i answers to a species-j call are Binomial(M_ij, nu q_ij) and A_ij = M_ij q_ij.

usage: python gen2.py OUT_DIR SPEC [SEED_OFFSET]
"""
import json
import sys
from pathlib import Path

import numpy as np

from gen import (CO_HI, CO_LO, DAY, HORIZON, NSP, co_count, daily, level, lomax, mix, urgency_draw,
                 urgency_moments)

# A: expected answers (rows: answering species, columns: calling species); L: individuals per species.
BENCH = {
    "c1": dict(seed=201, L=[1, 1, 1], A=[[0, .22, .18], [.20, 0, .22], [.18, .20, 0]], c=[4, 8, 5], g=[1.0, 1.2, .9],
               m=[.0024, .0023, .0025], amp=[.7, .5, .8], peak=[15, 16, 14], lev=("jump", .6, 2400),
               cm=dict(p=.30, n=("pois", 1.2), mix=mix(.8)), sal=("two", .2, 2.5, .8 / 2.3)),
    "c2": dict(seed=202, L=[2, 2, 2], A=[[.15, .14, .10], [.12, .14, .14], [.10, .12, .16]], c=[3, 7, 12], g=[.85, 1.1, 1.3],
               m=[.0020, .0021, .0019], amp=[.5, .7, .4], peak=[16, 15, 17], lev=("logou", .55, 3000),
               cm=dict(p=.25, n=("geom", 2.0), mix=mix(.7)), sal=("beta", 3.0, .45)),
    "c3": dict(seed=203, L=[1, 2, 3], A=[[0, .16, .14], [.20, .15, .12], [.24, .22, .20]], c=[5, 3.5, 10], g=[1.05, .9, 1.25],
               m=[.0024, .0022, .0018], amp=[.9, .8, .7], peak=[14, 15, 16], lev=("semimarkov", .65, 2000),
               cm=dict(p=.35, n=("unif", 4), mix=mix(.85)), sal=("three", (.2, 1.0, 2.6), (.4, .4, .2))),
    "c4": dict(seed=204, L=[3, 3, 3], A=[[.18, .12, .10], [.12, .18, .10], [.10, .12, .20]], c=[6, 3, 7], g=[1.0, .9, 1.1],
               m=[.0022, .0021, .0022], amp=[.6, .6, .6], peak=[15, 15, 15], lev=("jump", .55, 1600),
               cm=dict(p=.40, n=("pois", 1.0), mix=mix(.85)), sal=("two", .3, 2.8, .7 / 2.5)),
    "c5": dict(seed=205, L=[2, 1, 2], A=[[.16, .20, .12], [.18, 0, .20], [.14, .22, .14]], c=[9, 2.5, 4], g=[1.3, .85, 1.0],
               m=[.0021, .0024, .0021], amp=[.3, .7, .9], peak=[12, 18, 15], lev=("logou", .6, 2000),
               cm=dict(p=.20, n=("geom", 1.8), mix=mix(.6)), sal=("lnorm", .8, 2.6)),
    "c6": dict(seed=206, L=[1, 1, 2], A=[[0, .25, .15], [.25, 0, .15], [.22, .22, .14]], c=[2.2, 6, 14], g=[.8, 1.05, 1.35],
               m=[.0024, .0024, .0021], amp=[.8, .8, .8], peak=[16, 16, 16], lev=("semimarkov", .7, 3600),
               cm=dict(p=.30, n=("unif", 5), mix=mix(.8)), sal=("beta", 2.5, .3)),
}


def listeners(L):
    return np.array([[L[i] - (1 if i == j else 0) for j in range(NSP)] for i in range(NSP)])


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    M = listeners(spec["L"])
    q = np.where(M > 0, A / np.maximum(M, 1), 0.0)
    t_l, s_l, cause_l, par_l = [], [], [], []
    for i in range(NSP):
        bp, val = level(rng, *spec["lev"])
        top = val.max() * spec["m"][i] * (1 + spec["amp"][i])
        x = np.sort(rng.uniform(0.0, HORIZON, rng.poisson(top * HORIZON)))
        lam = val[np.searchsorted(bp, x, side="right") - 1] * spec["m"][i] * daily((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        for t0 in x[rng.random(len(x)) < lam / top]:
            root = len(t_l)
            t_l.append(float(t0)); s_l.append(i); cause_l.append(0); par_l.append(-1)
            cm = spec["cm"]
            if rng.random() < cm["p"]:
                n = co_count(rng, cm["n"])
                for r, d in zip(rng.choice(NSP, n, p=cm["mix"][i]), rng.uniform(CO_LO, CO_HI, n)):
                    if t0 + d < HORIZON:
                        t_l.append(float(t0 + d)); s_l.append(int(r)); cause_l.append(1); par_l.append(root)
    nu_l = list(urgency_draw(rng, spec["sal"], len(t_l)))
    front = list(range(len(t_l)))
    while front:
        nxt = []
        for k in front:
            j, tk, nu = s_l[k], t_l[k], nu_l[k]
            for i in range(NSP):
                if M[i, j] == 0:
                    continue
                p = nu * q[i, j]
                assert p <= 1.0 + 1e-12, (p, nu, q[i, j])
                nc = rng.binomial(M[i, j], min(p, 1.0))
                if nc:
                    for d in lomax(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + d < HORIZON:
                            t_l.append(tk + d); s_l.append(i); cause_l.append(2); par_l.append(k)
                            nu_l.append(float(urgency_draw(rng, spec["sal"], 1)[0]))
                            nxt.append(len(t_l) - 1)
        front = nxt
    t = np.round(np.asarray(t_l), 3); s = np.asarray(s_l); cause = np.asarray(cause_l); par = np.asarray(par_l)
    nu = np.asarray(nu_l)
    order = np.lexsort((s, t))
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    par = np.where(par[order] >= 0, inv[np.maximum(par[order], 0)], -1)
    return t[order], s[order], cause[order], par, nu[order]


def main(out, name, off=0):
    spec = BENCH[name]
    t, s, cause, par, nu = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "record.csv", "w", newline="\n") as fh:
        fh.write(f"start,end\n0.000,{HORIZON:.3f}\n")
    with open(out / "calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        fh.writelines(f"{a:.3f},{b}\n" for a, b in zip(t, s))
    np.savez_compressed(out / "latent.npz", cause=cause, par=par, nu=nu)
    A = np.asarray(spec["A"], float)
    mu, V, top = urgency_moments(spec["sal"])
    # realised offspring dispersion: total answers per call (complete information)
    nch = np.bincount(par[cause == 2], minlength=len(t))
    M = listeners(spec["L"])
    truth = dict(name=name, offset=off, A=A.tolist(), rho=float(max(abs(np.linalg.eigvals(A)))),
                 f=[float((cause[s == i] == 2).mean()) for i in range(NSP)], V=V, mean=mu, nu_max=top,
                 L=spec["L"], max_p=float(top * (A / np.maximum(M, 1)).max()), n_calls=int(len(t)),
                 offspring_mean=float(nch.mean()), offspring_dispersion=float(nch.var() / nch.mean()))
    with open(out / "truth.json", "w", newline="\n") as fh:
        json.dump(truth, fh, indent=1)
    print(json.dumps({k: truth[k] for k in ("name", "n_calls", "rho", "V", "L", "max_p", "f", "offspring_dispersion")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
