"""Candidate hidden forms after the 2-type design fell to the free-chain factorial HMM (hmm_free,
session 4): (c) three storm types with graded widths and dwells; (b) a slow season regime that shifts
the level and multiplies the width of the type-coupled fast factor.  Oracle = true structure started
at the truth (sparse engine engine_s); agent proxies from controls.py run on the same engine.
usage: python p10b.py <form> <rep0> <rep1> <n> <which: oracle,ref,hmm_free,hmm_free8,indep2_sm,indep2_geo,single_fast,...>
"""
import json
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
sys.path.insert(0, str(HERE))
import generate_data as gd                 # noqa: E402
import engine_s as oc                      # noqa: E402  (sparse engine; same component protocol)
sys.modules["oracle_core"] = oc
import controls                            # noqa: E402

MIN_RUN = gd.MIN_RUN


# ------------------------------------------------------------------ generator path for form (b)
def coupled_factor_b(n, spec, rng):
    """as generate_data.coupled_factor, plus a season regime that changes only at fast-run starts
    (a season visit is a geometric number of fast runs with mean season['runs']); the run value is
    levels[type] + season['shifts'][S] + season['mults'][S] * law(type).  Returns the factor."""
    probs = np.asarray(spec["type_probs"], float)
    levels = np.asarray(spec["levels"], float)
    se = spec["season"]
    sprobs = np.asarray(se["probs"], float)
    out = np.empty(n)
    t = 0
    j = int(rng.choice(len(levels), p=probs))
    runs_left = int(rng.geometric(1.0 / spec["type_runs"][j]))
    S = int(rng.choice(len(sprobs), p=sprobs))
    sruns_left = int(rng.geometric(1.0 / se["runs"]))
    while t < n:
        if runs_left == 0:
            j = int(rng.choice(len(levels), p=probs))
            runs_left = int(rng.geometric(1.0 / spec["type_runs"][j]))
        if sruns_left == 0:
            S = int(rng.choice(len(sprobs), p=sprobs))
            sruns_left = int(rng.geometric(1.0 / se["runs"]))
        d = spec["fast_dwell"][j]
        L = MIN_RUN - 1 + int(rng.geometric(1.0 / max(d - MIN_RUN + 1, 1.0001)))
        v = levels[j] + se["shifts"][S] + se["mults"][S] * gd.law(spec["fast_kind"][j], spec["fast_sd"][j], rng, 1)[0]
        out[t:t + L] = v
        t += L
        runs_left -= 1
        sruns_left -= 1
    return out - out.mean()


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    n = spec["n"]
    ls = np.full(n, spec["mu"])
    if "season" in spec["storm"]:
        ls = ls + coupled_factor_b(n, spec["storm"], rng)
    else:
        ls = ls + gd.coupled_factor(n, spec["storm"], rng)[0]
    for dwell, kind, sd in spec["slow"]:
        ls = ls + gd.slow_factor(n, dwell, kind, sd, rng)
    return np.exp(ls) * gd.gpd(n, spec["xi"], rng)


def storm_b(type_runs, levels, fast_dwell, fast_sd, fast_kind, type_probs, season):
    d = gd.storm(type_runs, levels, fast_dwell, fast_sd, fast_kind, type_probs)
    d["season"] = season
    return d


SLOW2 = [(400, "normal", 0.30), (3000, "normal", 0.30)]
YEAR = [(3000, "normal", 0.30)]
FORMS = {
    # (c) three types: as provisional hidden_3
    "t3": dict(xi=0.10, mu=0.5, storm=gd.storm([30, 14, 4], [0.5, 0.0, -0.5], [4.5, 10, 40], [0.60, 0.35, 0.10],
                                                ["normal"] * 3, [0.3, 0.4, 0.3]), slow=SLOW2),
    # (b) season-modulated width: 3 seasons (shift +-0.3, width x1.5 / x1 / x0.6), 2 types, + year factor
    "b1": dict(xi=0.10, mu=0.5, storm=storm_b([25, 6], [0.4, -0.4], [5, 25], [0.50, 0.15], ["normal", "normal"], [0.5, 0.5],
                                              dict(runs=40, shifts=[0.3, 0.0, -0.3], mults=[1.5, 1.0, 0.6], probs=[1 / 3] * 3)),
               slow=YEAR),
    # (b) milder multipliers
    "b2": dict(xi=0.10, mu=0.5, storm=storm_b([25, 6], [0.4, -0.4], [5, 25], [0.50, 0.15], ["normal", "normal"], [0.5, 0.5],
                                              dict(runs=40, shifts=[0.3, 0.0, -0.3], mults=[1.3, 1.0, 0.7], probs=[1 / 3] * 3)),
               slow=YEAR),
}


def law_grid(kind, sd, KF):
    if kind == "four" and KF == 4:
        c = sd / np.sqrt(1.05)
        z = c * np.array([-1.5, -0.5, 0.5, 1.5]); w = np.array([0.2, 0.3, 0.3, 0.2])
    else:
        z = norm.ppf((np.arange(KF) + 0.5) / KF) * sd; w = np.full(KF, 1.0 / KF)
    return z, np.log(w[1:] / w[0])


def oracle_fit(x, spec, KF=4, maxiter=300):
    st = spec["storm"]
    KT = len(st["levels"])
    lev = np.asarray(st["levels"], float)
    rates = [1.0 / max(st["fast_dwell"][j] - MIN_RUN + 1, 1.5) for j in range(KT)]
    if "season" in st:
        se = st["season"]
        KS = len(se["probs"])
        cf = oc.SeasonCoupledFast(KS, KT, KF)
        grids, etas = [], []
        for j in range(KT):
            z, eta = law_grid(st["fast_kind"][j], st["fast_sd"][j], KF)
            grids.append(se["mults"][0] * z)
            etas.append(eta)
        th_c = cf.init([1 / r for r in rates], st["type_runs"], se["runs"], list(lev[1:] - lev[0]),
                       list(np.asarray(se["shifts"][1:]) - se["shifts"][0]),
                       list(np.asarray(se["mults"][1:]) / se["mults"][0]), grids, fast_eta=etas,
                       type_eta=[np.log(st["type_probs"][j] / st["type_probs"][0]) for j in range(1, KT)],
                       season_eta=[np.log(se["probs"][j] / se["probs"][0]) for j in range(1, KS)])
        mu0 = spec["mu"] + lev[0] + se["shifts"][0]
    else:
        cf = oc.CoupledFast(KT, KF)
        tp, z0 = [], []
        for j in range(KT):
            z, eta = law_grid(st["fast_kind"][j], st["fast_sd"][j], KF)
            tp += [oc._logit(rates[j]), oc._logit(1 / st["type_runs"][j])] + list(eta)
            z0.append(z)
        tp += [np.log(st["type_probs"][j] / st["type_probs"][0]) for j in range(1, KT)]
        base = [lev[j] + z0[j][0] for j in range(KT)]
        vT = [base[j] - base[0] for j in range(1, KT)]
        vF = []
        for j in range(KT):
            vF += list(z0[j][1:] - z0[j][0])
        th_c = np.array(tp + vT + vF)
        mu0 = spec["mu"] + base[0]
    comps, blocks = [cf], [th_c]
    for dwell, kind, sd in spec["slow"]:
        comps.append(oc.Binary())
        z = norm.ppf([0.25, 0.75]) * sd
        blocks.append(np.array([oc._logit(1 / dwell), z[1] - z[0], 0.0]))
        mu0 += z[0]
    m = oc.Model(x, comps)
    th0 = np.concatenate([[spec["xi"], mu0]] + blocks)
    t0 = time.time()
    ll0 = m.loglik(th0)
    th, ll = m.fit(th0, maxiter=maxiter)
    return float(th[0]), (round(ll0, 1), round(ll, 1)), m.describe(th), m.nev, m.NS, round(time.time() - t0, 1)


def run(form, rep0, rep1, n, which):
    base = FORMS[form]
    for rep in range(rep0, rep1):
        spec = dict(base, n=n, seed=7000 * (zlib.crc32(form.encode()) % 1000) + rep)
        x = simulate(spec, spec["seed"])
        o = {"n": int(x.size)}
        for w in which:
            t0 = time.time()
            if w == "oracle":
                o[w], o[w + "_ll"], o[w + "_desc"], o[w + "_nev"], o[w + "_NS"], o[w + "_t"] = oracle_fit(x, spec)
            elif w == "ref":
                import estimate as shipped
                xi, cur = shipped.estimate(x, workers=1)
                o["ref"], o["ref_desc"], o["ref_t"] = xi, shipped.Model(x, cur["comps"]).describe(cur["th"]), round(time.time() - t0, 1)
            else:
                o[w], o[w + "_t"] = float(controls.METHODS[w](x)), round(time.time() - t0, 1)
            print(form, rep, w, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k.startswith(w) or k == "n"}, default=str), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(","))
