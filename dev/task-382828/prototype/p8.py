"""Synchronised-type coupled forms (gen5): oracle (SMCoupled3) vs independent agent models.
usage: python p8.py <form> <rep0> <rep1> [n] [which]"""
import sys, time, json, zlib
import numpy as np
from scipy.stats import norm
import gen5, pjg, pjg3, search, p7

M = 3
SLOW = [("redraw", 400, "normal", 0.3, {}), ("redraw", 3000, "normal", 0.3, {})]
# ("coupled", type_visit_runs, levels, fast_dwell, fast_sd, fast_kind, type_probs)
FORMS = {
    "s1": (0.10, [("coupled", [25, 6], [0.4, -0.4], [4.5, 25], [0.6, 0.15], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    "s2": (0.10, [("coupled", [25, 6], [0.4, -0.4], [5, 25], [0.5, 0.15], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    "s3": (0.10, [("coupled", [30, 5], [0.5, -0.33], [4, 30], [0.7, 0.10], ["normal", "normal"], [0.4, 0.6])] + SLOW),
    "s4": (0.10, [("coupled", [25, 6], [0.4, -0.4], [4.5, 25], [0.6, 0.15], ["two", "normal"], [0.5, 0.5])] + SLOW),
    "s2d": (0.10, [("coupled", [25, 6], [0.4, -0.4], [5, 25], [0.5, 0.15], ["four", "four"], [0.5, 0.5])] + SLOW),
    "s0": (0.10, [("coupled", [20, 20], [0.0, 0.0], [8, 8], [0.4, 0.4], ["normal", "normal"], [0.5, 0.5])] + SLOW),
}


def oracle_fit(x, comps, KF=4):
    mcomps, blocks = [], []
    mu0 = 0.5
    for c in comps:
        if c[0] == "coupled":
            _, tr, lev, fd, fs, fk, tp = c
            KT = len(lev)
            comp = pjg3.SMCoupled3(KT, KF, M)
            tpar = []
            vF = []
            for j in range(KT):
                z = norm.ppf((np.arange(KF) + 0.5) / KF) * fs[j]
                tpar += [pjg._logit(1 / (fd[j] - M + 1)), pjg._logit(1 / tr[j])] + [0.0] * (KF - 1)
                vF += list(z[1:] - z[0])
            tpar += [np.log(tp[j] / tp[0]) for j in range(1, KT)]
            lev = np.asarray(lev, float)
            lev = lev - (np.asarray(tp) * lev).sum()
            vT = [lev[j] - lev[0] for j in range(1, KT)]
            mcomps.append(comp)
            blocks.append(np.array(tpar + vT + vF))
            mu0 += lev[0] + norm.ppf(0.125) * fs[0]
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


def run(form, rep0, rep1, n, which):
    xi, comps = FORMS[form]
    for rep in range(rep0, rep1):
        rng = np.random.default_rng(4000 * (zlib.crc32(form.encode()) % 1000) + rep)
        x, ls, meta = gen5.simulate(n, xi, comps, M, rng)
        o = {"sd_logs": round(float(ls.std()), 3)}
        t0 = time.time()
        for w in which:
            if w.startswith("oracle") and w != "oracle":
                kf = int(w[6:])
                o[w], _, _, o[w + "_desc"], _, _ = oracle_fit(x, comps, KF=kf)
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
            o["a2sm"], o["a2sm_ll"], o["a2sm_d"] = p7.agent_a2sm(x)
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
