"""Prototype 4: does type-coupled fast dynamics break the independent-component models?
usage: python p4.py <form> <rep0> <rep1> [n] [which]"""
import sys, time, json, zlib
import numpy as np
import gen3, est, est_k, pj, p3

SLOW = [("redraw", 400, "normal", 0.3, {}), ("redraw", 3000, "normal", 0.3, {})]
FORMS = {
    # independent control: one fast component
    "base":  (0.10, [("redraw", 8, "normal", 0.4, {})] + SLOW),
    # coupling in both dwell and sd (convective A: fast & wide; stratiform B: slow & narrow)
    "cpl1":  (0.10, [("coupled", 120, [0.4, -0.4], [4, 20], [0.6, 0.15], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    # coupling in sd only
    "cpl2":  (0.10, [("coupled", 120, [0.4, -0.4], [6, 6], [0.6, 0.1], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    # coupling in dwell only
    "cpl3":  (0.10, [("coupled", 120, [0.4, -0.4], [4, 30], [0.4, 0.4], ["normal", "normal"], [0.5, 0.5])] + SLOW),
    # stronger: rarer convective type with very wide fast law
    "cpl4":  (0.10, [("coupled", 150, [0.7, -0.3], [4, 25], [0.7, 0.15], ["normal", "normal"], [0.3, 0.7])] + SLOW),
    # no level offset between types: coupling only in the dynamics
    "cpl5":  (0.10, [("coupled", 120, [0.0, 0.0], [4, 25], [0.6, 0.15], ["normal", "normal"], [0.5, 0.5])] + SLOW),
}


def run(form, rep0, rep1, n, which):
    xi, comps = FORMS[form]
    for rep in range(rep0, rep1):
        rng = np.random.default_rng(2000 * (zlib.crc32(form.encode()) % 1000) + rep)
        x, ls, meta = gen3.simulate(n, xi, comps, rng)
        o = {"sd_logs": round(float(ls.std()), 3)}
        t0 = time.time()
        if "ref" in which:
            b = pj.greedy(x, K=2, dwell_inits=(6.0, 60.0, 600.0))
            o["ref"] = b["xi"]; o["ref_C"] = len(b["Ks"]); o["ref_desc"] = [(d[0], d[1]) for d in b["desc"]]
            o["ref_trace"] = [(c, round(a, 4), round(l, 1)) for c, a, l, bi in b["trace"]]
            o["t_ref"] = round(time.time() - t0, 1)
        if "pair" in which:
            o["pair"] = est.pair_ratio(x)
        if "a2" in which:
            t1 = time.time()
            o["a2"], o["a2_ll"], d = p3.agent_pj(x, [5, 5], [(300.0, 6.0), (60.0, 5.0)])
            o["a2_d"] = [(q[0], q[1]) for q in d]; o["t_a2"] = round(time.time() - t1, 1)
        if "a3" in which:
            t1 = time.time()
            o["a3"], o["a3_ll"], d = p3.agent_pj(x, [4, 4, 4], [(2000.0, 150.0, 6.0), (500.0, 40.0, 5.0)])
            o["a3_d"] = [(q[0], q[1]) for q in d]; o["t_a3"] = round(time.time() - t1, 1)
        if "kbic" in which:
            t1 = time.time()
            rk = est_k.fit_bic(x, Kmax=7, restarts=1)
            o["kbic"] = rk["xi"]; o["kbic_K"] = rk["K"]; o["t_kbic"] = round(time.time() - t1, 1)
        o["sec"] = round(time.time() - t0, 1)
        print(form, rep, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()},
                                    default=lambda z: [round(float(u), 4) for u in z]), flush=True)


if __name__ == "__main__":
    which = sys.argv[5].split(",") if len(sys.argv) > 5 else ["ref", "pair", "a2", "a3", "kbic"]
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40000, which)
