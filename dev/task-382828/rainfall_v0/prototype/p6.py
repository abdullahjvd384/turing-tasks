"""Oracle-structure fit (coupled block with 5 fast points + the slow components), initialised near
the truth: the noise floor of a well-specified reference.  usage: python p6.py <form> <rep0> <rep1> [n]"""
import sys, time, json, zlib
import numpy as np
from scipy.stats import norm
import gen3, pjg, p4


def oracle_init(c):
    _, td, lev, fd, fs, fk, tp = c
    KT, KF = len(lev), 5
    comp = pjg.Coupled(KT, KF)
    z = norm.ppf([0.1, 0.3, 0.5, 0.7, 0.9])
    tpar = [pjg._logit(1 / td)] + [np.log(tp[j] / tp[0]) for j in range(1, KT)]
    for j in range(KT):
        tpar += [pjg._logit(1 / fd[j])] + [0.0] * (KF - 1)
    lev = np.asarray(lev, float)
    vT = [lev[j] - lev[0] for j in range(1, KT)]
    vF = []
    for j in range(KT):
        vals = z * fs[j]
        vF += list(vals[1:] - vals[0])
    return comp, np.array(tpar + vT + vF)


def run(form, rep0, rep1, n):
    xi, comps = p4.FORMS[form]
    for rep in range(rep0, rep1):
        rng = np.random.default_rng(2000 * (zlib.crc32(form.encode()) % 1000) + rep)
        x, ls, meta = gen3.simulate(n, xi, comps, rng)
        t0 = time.time()
        mcomps, blocks = [], []
        for c in comps:
            if c[0] == "coupled":
                comp, th = oracle_init(c)
                mcomps.append(comp); blocks.append(th)
            else:
                comp = pjg.Redraw(3)
                z = norm.ppf([0.2, 0.5, 0.8]) * c[3]
                mcomps.append(comp); blocks.append(np.array([pjg._logit(1 / c[1])] + list(z[1:] - z[0]) + [0.0, 0.0]))
        m = pjg.Model(x, mcomps)
        th0 = np.concatenate([[0.10, 0.5 - sum(float(norm.ppf(0.1) * c[4][0]) if c[0] == "coupled" else float(norm.ppf(0.2) * c[3]) for c in comps)]] + blocks)
        ll0 = m.loglik(th0)
        r = m.fit(th0, maxiter=400, min_dwell=2.0)
        o = {"oracle": float(r.x[0]), "ll_init": round(ll0, 2), "ll_fit": round(-r.fun, 2), "desc": m.describe(r.x),
             "nev": m.nev, "sec": round(time.time() - t0, 1)}
        # profile check: refit with xi fixed at the truth
        lo = list(m.fit.__defaults__)  # unused
        print(form, rep, json.dumps(o, default=str), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40000)
