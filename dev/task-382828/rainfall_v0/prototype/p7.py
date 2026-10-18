"""Semi-Markov (min run M) coupled forms: oracle-structure fit vs independent agent models.
usage: python p7.py <form> <rep0> <rep1> [n] [which]"""
import sys, time, json, zlib
import numpy as np
from scipy.stats import norm
import gen4, pjg, pjg2, search

M = 3
SLOW = [("redraw", 400, "normal", 0.3, {}), ("redraw", 3000, "normal", 0.3, {})]
FORMS = {
    "cpl1m3": (0.10, [("coupled", 120, [0.4, -0.4], [4.5, 20], [0.6, 0.15], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    "cpl6m3": (0.10, [("coupled", 120, [0.4, -0.4], [5, 25], [0.5, 0.15], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    "cpl7m3": (0.10, [("coupled", 150, [0.5, -0.3], [4, 30], [0.6, 0.25], ["normal", "normal"], [0.4, 0.6])] + SLOW),
    "cpl8m3": (0.10, [("coupled", 150, [0.5, -0.33], [4, 30], [0.8, 0.1], ["normal", "normal"], [0.4, 0.6])] + SLOW),
    "cplAm3": (0.10, [("coupled", 120, [0.4, -0.4], [5, 25], [0.4, 0.15], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    "cplBm3": (0.10, [("coupled", 120, [0.4, -0.4], [5, 25], [0.5, 0.15], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    "cplCm3": (0.10, [("coupled", 120, [0.4, -0.4], [6, 30], [0.6, 0.15], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    "basem3": (0.10, [("redraw", 8, "normal", 0.4, {})] + SLOW),
}


def oracle_fit(x, comps):
    mcomps, blocks = [], []
    mu0 = 0.5
    for c in comps:
        if c[0] == "coupled":
            _, td, lev, fd, fs, fk, tp = c
            KT, KF = len(lev), 4
            comp = pjg2.SMCoupled2(KT, KF, M)
            z = norm.ppf([0.125, 0.375, 0.625, 0.875]) * max(fs)
            tpar = [pjg._logit(1 / td)] + [np.log(tp[j] / tp[0]) for j in range(1, KT)]
            for j in range(KT):
                w = norm.pdf(z, 0, fs[j]) + 1e-6
                w /= w.sum()
                tpar += [pjg._logit(1 / (fd[j] - M + 1))] + list(np.log(w[1:] / w[0]))
            lev = np.asarray(lev, float)
            lev = lev - (np.asarray(tp) * lev).sum()
            vp = [lev[j] - lev[0] for j in range(1, KT)] + list(z[1:] - z[0])
            mcomps.append(comp)
            blocks.append(np.array(tpar + vp))
            mu0 += lev[0] + z[0]
        else:
            comp = pjg.Redraw(2)
            z = norm.ppf([0.25, 0.75]) * c[3]
            mcomps.append(comp)
            blocks.append(np.array([pjg._logit(1 / c[1])] + list(z[1:] - z[0]) + [0.0]))
            mu0 += z[0]
    m = pjg.Model(x, mcomps)
    th0 = np.concatenate([[0.10, mu0]] + blocks)
    ll0 = m.loglik(th0)
    r = m.fit(th0, maxiter=400, min_dwell=1.5)
    return float(r.x[0]), ll0, -r.fun, m.describe(r.x), m.nev, m.NS


def agent_a2sm(x):
    c = [pjg.SMRedraw(4, M), pjg.SMRedraw(4, M)]
    return search.fixed(x, c, [(c[0].init(300, 0.3), c[1].init(4, 0.3)), (c[0].init(60, 0.3), c[1].init(3, 0.3))], min_dwell=1.5)


def run(form, rep0, rep1, n, which):
    xi, comps = FORMS[form]
    for rep in range(rep0, rep1):
        rng = np.random.default_rng(3000 * (zlib.crc32(form.encode()) % 1000) + rep)
        x, ls, meta = gen4.simulate(n, xi, comps, M, rng)
        o = {"sd_logs": round(float(ls.std()), 3)}
        t0 = time.time()
        if "oracle" in which:
            o["oracle"], ll0, ll1, o["oracle_desc"], nev, NS = oracle_fit(x, comps)
            o["oracle_ll"] = (round(ll0, 1), round(ll1, 1))
            o["oracle_nev"] = nev
            o["NS"] = NS
            o["t_oracle"] = round(time.time() - t0, 1)
        if "a2g" in which:
            t1 = time.time()
            o["a2g"], o["a2g_ll"], o["a2g_d"] = search.agent_a2(x)
            o["t_a2g"] = round(time.time() - t1, 1)
        if "a2sm" in which:
            t1 = time.time()
            o["a2sm"], o["a2sm_ll"], o["a2sm_d"] = agent_a2sm(x)
            o["t_a2sm"] = round(time.time() - t1, 1)
        if "a3g" in which:
            t1 = time.time()
            o["a3g"], o["a3g_ll"], o["a3g_d"] = search.agent_a3(x)
            o["t_a3g"] = round(time.time() - t1, 1)
        o["sec"] = round(time.time() - t0, 1)
        print(form, rep, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}, default=str), flush=True)


if __name__ == "__main__":
    which = sys.argv[5].split(",") if len(sys.argv) > 5 else ["oracle", "a2g", "a2sm"]
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40000, which)
