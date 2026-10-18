"""Prototype 3: cascade forms; reference = greedy binary-component sieve; agent-like models.
usage: python p3.py <form> <rep0> <rep1> [n] [which]"""
import sys, time, json, zlib
import numpy as np
import gen, est, est4, est_k, pj

N = ("normal", {})
FORMS = {
    "flat": (0.10, []),
    "j6n": (0.10, [(6, "normal", 0.5, {})]),
    "j10n": (0.10, [(10, "normal", 0.5, {})]),
    "f6s300": (0.10, [(6, "normal", 0.4, {}), (300, "normal", 0.4, {})]),
    "cA": (0.10, [(d, "two", 0.25, {"p": 0.5}) for d in (6, 24, 96, 384, 1536)]),
    "cB": (0.10, [(d, "normal", 0.22, {}) for d in (5, 15, 45, 135, 405, 1215)]),
    "cC": (0.10, [(3, "normal", 0.2, {}), (12, "normal", 0.3, {}), (50, "normal", 0.3, {}), (200, "normal", 0.3, {}), (1000, "normal", 0.3, {})]),
    "cD": (0.10, [(d, "normal", 0.35, {}) for d in (8, 60, 600)]),
    "cE": (0.10, [(6, "two", 0.45, {"p": 0.3}), (60, "normal", 0.3, {}), (600, "normal", 0.3, {})]),
    "cI": (0.10, [(d, "normal", 0.3, {}) for d in (4, 10, 25, 60, 500)]),
    "cJ": (0.10, [(d, "two", 0.3, {"p": 0.5}) for d in (5, 12, 30, 75)] + [(600, "normal", 0.3, {})]),
    "cF": (0.10, [(d, "normal", 0.3, {}) for d in (8, 30, 120, 500)]),
}


def agent_pj(x, Ks, dwells):
    """fixed-structure product model (an agent's 1- or 2-component HMM with a flexible K-point law)"""
    th, ll = pj.gpd0(x)
    m = pj.PJ(x, Ks)
    best = None
    for dw in dwells:
        add = []
        for K, d0 in zip(Ks, dw):
            add += [np.log((1 / d0) / (1 - 1 / d0))] + list(np.linspace(0.3, 0.3 * (K - 1), K - 1)) + [0.0] * (K - 1)
        th0 = np.concatenate([th, add])
        th0[1] -= sum(0.15 * (K - 1) for K in Ks)
        res = m.fit(th0)
        if best is None or res.fun < best.fun:
            best = res
    return float(best.x[0]), -best.fun, pj.describe(m, best.x)


def run(form, rep0, rep1, n, which):
    xi, comps = FORMS[form]
    for rep in range(rep0, rep1):
        rng = np.random.default_rng(1000 * (zlib.crc32(form.encode()) % 1000) + rep)
        x, ls = gen.simulate(n, xi, comps, rng)
        o = {}
        t0 = time.time()
        if "ref" in which:
            b = pj.greedy(x, K=2)
            o["ref"] = b["xi"]; o["ref_C"] = len(b["Ks"]); o["ref_desc"] = [(d[0], d[1]) for d in b["desc"]]
            o["ref_trace"] = [(c, round(a, 4), round(l, 1)) for c, a, l, bi in b["trace"]]
            o["t_ref"] = round(time.time() - t0, 1)
        if "pair" in which:
            o["pair"] = est.pair_ratio(x)
        if "a1" in which:
            o["a1"], o["a1_ll"], o["a1_d"] = agent_pj(x, [7], [(6.0,), (60.0,)])
        if "a2" in which:
            o["a2"], o["a2_ll"], o["a2_d"] = agent_pj(x, [5, 5], [(300.0, 6.0), (60.0, 5.0)])
            o["a2_d"] = [(d[0], d[1]) for d in o["a2_d"]]
        if "h1u" in which:
            t1 = time.time()
            r = est4.fit(x, [dict(K=41, kind="uniform", q=0.8)], delta=0.15)
            o["h1u"] = r["xi"]; o["h1u_q"] = r["q"][0]; o["t_h1u"] = round(time.time() - t1, 1)
        if "kbic" in which:
            t1 = time.time()
            rk = est_k.fit_bic(x, Kmax=8, restarts=1)
            o["kbic"] = rk["xi"]; o["kbic_K"] = rk["K"]; o["t_kbic"] = round(time.time() - t1, 1)
        o["sec"] = round(time.time() - t0, 1)
        print(form, rep, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()},
                                    default=lambda z: [round(float(u), 4) for u in z]), flush=True)


if __name__ == "__main__":
    which = sys.argv[5].split(",") if len(sys.argv) > 5 else ["ref", "pair", "a1", "a2", "h1u", "kbic"]
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40000, which)
