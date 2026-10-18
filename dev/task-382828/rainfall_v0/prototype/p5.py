"""Coupled reference (structure search with a type x fast block) and AR agent proxy on p4 forms.
usage: python p5.py <form> <rep0> <rep1> [n] [which]"""
import sys, time, json, zlib
import numpy as np
import gen3, search, p4


def run(form, rep0, rep1, n, which):
    xi, comps = p4.FORMS[form]
    for rep in range(rep0, rep1):
        rng = np.random.default_rng(2000 * (zlib.crc32(form.encode()) % 1000) + rep)
        x, ls, meta = gen3.simulate(n, xi, comps, rng)
        o = {}
        t0 = time.time()
        if "refc" in which:
            b = search.greedy(x, allow_coupled=True, verbose=True)
            o["refc"] = b["xi"]; o["refc_C"] = len(b["comps"]); o["refc_desc"] = b["desc"]
            o["refc_trace"] = [(c, round(a, 4), round(l, 1), tag) for c, a, l, tag in b["trace"]]
            o["t_refc"] = round(time.time() - t0, 1)
        if "a2ar" in which:
            t1 = time.time()
            o["a2ar"], o["a2ar_ll"], o["a2ar_d"] = search.agent_a2ar(x)
            o["t_a2ar"] = round(time.time() - t1, 1)
        o["sec"] = round(time.time() - t0, 1)
        print(form, rep, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}, default=str), flush=True)


if __name__ == "__main__":
    which = sys.argv[5].split(",") if len(sys.argv) > 5 else ["refc", "a2ar"]
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40000, which)
