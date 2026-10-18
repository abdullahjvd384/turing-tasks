"""Prototype 2 (true MLE): biases of plausible agent models on candidate hidden forms.
usage: python p2.py <form> <rep0> <rep1> [n]"""
import sys, time, json, zlib
import numpy as np
import gen, est, est4, est_k

FORMS = {
    "j3n":   (0.10, [(3, "normal", 0.5, {})]),
    "j6n":   (0.10, [(6, "normal", 0.5, {})]),
    "j3two": (0.10, [(3, "two", 0.5, {"p": 0.3})]),
    "j6two": (0.10, [(6, "two", 0.5, {"p": 0.3})]),
    "j3exp": (0.10, [(3, "exp", 0.5, {})]),
    "f3s300n": (0.10, [(3, "normal", 0.4, {}), (300, "normal", 0.4, {})]),
    "f6s300n": (0.10, [(6, "normal", 0.4, {}), (300, "normal", 0.4, {})]),
    "f3two_s300n": (0.10, [(3, "two", 0.45, {"p": 0.3}), (300, "normal", 0.4, {})]),
    "f6two_s300n": (0.10, [(6, "two", 0.45, {"p": 0.3}), (300, "normal", 0.4, {})]),
    "f2m15s400": (0.10, [(2, "normal", 0.35, {}), (15, "normal", 0.35, {}), (400, "normal", 0.35, {})]),
    "f4m40": (0.10, [(4, "normal", 0.4, {}), (40, "normal", 0.4, {})]),
}


def to_free(r, kinds_old, kinds_new):
    """initial theta for a model nested above fit r (normal -> free laws)."""
    C = len(kinds_old)
    th = list(r["theta"][:1 + C])
    pos = 1 + C
    for c in range(C):
        npar = 2 if kinds_old[c] == "normal" else r["p"][c].size
        if kinds_old[c] == "normal" and kinds_new[c] == "free":
            th += list(np.log(r["p"][c] + 1e-10))
        else:
            th += list(r["theta"][pos:pos + npar])
        pos += npar
    return np.array(th)


def run(form, rep0, rep1, n):
    xi, comps = FORMS[form]
    for rep in range(rep0, rep1):
        rng = np.random.default_rng(1000 * (zlib.crc32(form.encode()) % 1000) + rep)
        x, ls = gen.simulate(n, xi, comps, rng)
        o = {}
        t0 = time.time()
        o["pair"] = est.pair_ratio(x)
        c1n = [dict(K=23, kind="normal", q=0.8, sd=0.5)]
        r1n = est4.fit(x, c1n)
        o["h1n"] = r1n["xi"]; o["h1n_ll"] = r1n["ll"]
        c1f = [dict(K=23, kind="free", q=0.8, sd=0.5)]
        r1f = est4.fit(x, c1f, theta0=to_free(r1n, ["normal"], ["free"]))
        o["h1f"] = r1f["xi"]; o["h1f_ll"] = r1f["ll"]; o["h1f_k"] = r1f["k"]
        o["t1"] = time.time() - t0
        best = None
        for init in ([dict(K=13, kind="normal", q=0.995, sd=0.3), dict(K=17, kind="normal", q=0.7, sd=0.4)],
                     [dict(K=13, kind="normal", q=0.97, sd=0.3), dict(K=17, kind="normal", q=0.5, sd=0.4)]):
            r = est4.fit(x, init)
            if best is None or r["ll"] > best["ll"]:
                best = r
        r2n = best
        o["h2n"] = r2n["xi"]; o["h2n_ll"] = r2n["ll"]; o["h2n_q"] = r2n["q"]
        c2 = [dict(K=13, kind="free"), dict(K=17, kind="free")]
        r2f = est4.fit(x, c2, theta0=to_free(r2n, ["normal", "normal"], ["free", "free"]))
        o["h2nf"] = r2f["xi"]; o["h2nf_ll"] = r2f["ll"]; o["h2nf_q"] = r2f["q"]; o["h2nf_k"] = r2f["k"]
        o["t2"] = time.time() - t0
        rk = est_k.fit_bic(x, Kmax=7, restarts=1)
        o["kbic"] = rk["xi"]; o["kbic_K"] = rk["K"]; o["kbic_trace"] = [(a, round(b, 4), round(c, 1)) for a, b, c, d in rk["trace"]]
        o["sec"] = time.time() - t0
        print(form, rep, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()},
                                    default=lambda z: [round(float(u), 4) for u in z]), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40000)
