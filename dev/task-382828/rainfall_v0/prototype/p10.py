"""Grid check and replicates with the SHIPPED engine (solution/estimate.py classes) and the shipped
generator (provenance/generate_data.py). The oracle is the true structure (CoupledFast(KT, KF) +
one Binary per slow factor) started at the truth; 'ref' is the shipped reference search.
usage: python p10.py <form> <rep0> <rep1> <n> <which: oracle4,oracle5,oracle6,ref,single_fast,indep2_sm,indep2_geo,indep3_sm,ar2,kstate_bic>
"""
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance"))
sys.path.insert(0, str(HERE.parents[2] / "tasks" / "task-382828" / "solution"))
sys.path.insert(0, str(HERE.parent / "evidence"))
import generate_data as gd                 # noqa: E402
import estimate as oc                      # noqa: E402
sys.modules["oracle_core"] = oc
import controls                            # noqa: E402

SLOW = [(400, "normal", 0.30), (3000, "normal", 0.30)]
FORMS = {
    "s1": dict(xi=0.10, mu=0.5, storm=gd.storm([25, 6], [0.4, -0.4], [4.5, 25], [0.60, 0.15], ["normal", "normal"], [0.5, 0.5]), slow=SLOW),
    "s2": dict(xi=0.10, mu=0.5, storm=gd.storm([25, 6], [0.4, -0.4], [5, 25], [0.50, 0.15], ["normal", "normal"], [0.5, 0.5]), slow=SLOW),
    "s3": dict(xi=0.10, mu=0.5, storm=gd.storm([30, 5], [0.5, -0.33], [4, 30], [0.70, 0.10], ["normal", "normal"], [0.4, 0.6]), slow=SLOW),
    "s2d": dict(xi=0.10, mu=0.5, storm=gd.storm([25, 6], [0.4, -0.4], [5, 25], [0.50, 0.15], ["four", "four"], [0.5, 0.5]), slow=SLOW),
    "s0": dict(xi=0.10, mu=0.5, storm=gd.storm([20, 20], [0.0, 0.0], [8, 8], [0.40, 0.40], ["normal", "normal"], [0.5, 0.5]), slow=SLOW),
}


def law_grid(kind, sd, KF):
    """KF-point start for a fast law of the given kind/sd: values (first = 0 offset) and log-weights"""
    if kind == "four" and KF == 4:
        c = sd / np.sqrt(1.05)
        z = c * np.array([-1.5, -0.5, 0.5, 1.5]); w = np.array([0.2, 0.3, 0.3, 0.2])
    else:
        z = norm.ppf((np.arange(KF) + 0.5) / KF) * sd; w = np.full(KF, 1.0 / KF)
    return z, np.log(w[1:] / w[0])


def oracle_fit(x, spec, KF, maxiter=300):
    st = spec["storm"]
    KT = len(st["levels"])
    cf = oc.CoupledFast(KT, KF)
    tp, z0 = [], []
    for j in range(KT):
        z, eta = law_grid(st["fast_kind"][j], st["fast_sd"][j], KF)
        tp += [oc._logit(1 / max(st["fast_dwell"][j] - oc.MIN_RUN + 1, 1.5)), oc._logit(1 / st["type_runs"][j])] + list(eta)
        z0.append(z)
    tp += [np.log(st["type_probs"][j] / st["type_probs"][0]) for j in range(1, KT)]
    lev = np.asarray(st["levels"], float)
    base = [lev[j] + z0[j][0] for j in range(KT)]
    vT = [base[j] - base[0] for j in range(1, KT)]
    vF = []
    for j in range(KT):
        vF += list(z0[j][1:] - z0[j][0])
    comps = [cf]
    blocks = [np.array(tp + vT + vF)]
    mu0 = spec["mu"] + base[0]
    for dwell, kind, sd in spec["slow"]:
        b = oc.Binary()
        comps.append(b)
        z = norm.ppf([0.25, 0.75]) * sd
        blocks.append(np.array([oc._logit(1 / dwell), z[1] - z[0], 0.0]))
        mu0 += z[0]
    m = oc.Model(x, comps)
    th0 = np.concatenate([[spec["xi"], mu0]] + blocks)
    t0 = time.time()
    ll0 = -m.nll(th0)[0]
    th, ll = m.fit(th0, maxiter=maxiter)
    return float(th[0]), (round(ll0, 1), round(ll, 1)), m.describe(th), m.nev, m.NS, round(time.time() - t0, 1)


def run(form, rep0, rep1, n, which):
    base = FORMS[form]
    for rep in range(rep0, rep1):
        spec = dict(base, n=n, seed=5000 * (zlib.crc32(form.encode()) % 1000) + rep)
        x = gd.simulate(spec, spec["seed"])
        o = {"n": int(x.size)}
        for w in which:
            t0 = time.time()
            if w.startswith("oracle"):
                KF = int(w[6:])
                o[w], o[w + "_ll"], o[w + "_desc"], o[w + "_nev"], o[w + "_NS"], o[w + "_t"] = oracle_fit(x, spec, KF)
            elif w == "ref":
                xi, cur = oc.estimate(x, workers=2)
                o["ref"], o["ref_desc"], o["ref_t"] = xi, oc.Model(x, cur["comps"]).describe(cur["th"]), round(time.time() - t0, 1)
            else:
                o[w], o[w + "_t"] = float(controls.METHODS[w](x)), round(time.time() - t0, 1)
            print(form, rep, w, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k.startswith(w) or k == "n"}, default=str), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(","))
