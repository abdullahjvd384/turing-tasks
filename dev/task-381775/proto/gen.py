"""Kill-fast prototype generator (#381775): ICU alarm / intervention cascades with deferred charting.

Types: 0 monitor alarms, 1 pump alarms (both stamped by the devices at their true times), 2 nursing interventions
(recorded at the time their chart entry is SAVED). Linear 3-type Hawkes, truncated Lomax kernels on [0, 600] s per
triggering type. Exogenous rates constant here (prototype isolates the charting crux; the level comes later).

Charting: the nurse tries to save the entry D0 seconds after the intervention (D0 iid from a mixture: real-time
component U[0, rt_max] with weight w, delayed component U[d_lo, d_hi]); the bedside terminal is busy for Q = 60 s
after every alarm (type 0 or 1); a save attempt that falls in a busy stretch is saved when the stretch ends.

usage: python gen.py OUT_DIR SPEC_NAME [SEED]
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
L_CUT = 600.0
Q = 60.0
AUDIT = 0.08

SPECS = {
    "p1": dict(seed=11, T=30 * 86400.0, m=[.0015, .0010, .0012],
               A=[[.15, .05, .50], [.05, .10, .25], [.30, .25, .05]], c=[6, 8, 1.5], g=[.6, .5, .7],
               chart=dict(w=.45, rt=1.0, lo=30.0, hi=240.0)),
    "dbg": dict(seed=9, T=3 * 86400.0, m=[.0015, .0010, .0012],
               A=[[.15, .05, .50], [.05, .10, .25], [.30, .25, .05]], c=[6, 8, 1.5], g=[.6, .5, .7],
               chart=dict(w=.45, rt=1.0, lo=30.0, hi=240.0)),
    "p2": dict(seed=12, T=30 * 86400.0, m=[.0018, .0008, .0010],
               A=[[.20, .10, .40], [.00, .15, .35], [.20, .10, .10]], c=[4, 9, 2.0], g=[.5, .7, .6],
               chart=dict(w=.35, rt=2.0, lo=10.0, hi=300.0)),
    "p3": dict(seed=13, T=30 * 86400.0, m=[.0012, .0012, .0014],
               A=[[.10, .05, .60], [.05, .05, .10], [.40, .10, .00]], c=[3, 5, 1.0], g=[.7, .6, .8],
               chart=dict(w=.55, rt=0.5, lo=60.0, hi=180.0)),
}


def lomax(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def simulate(spec, rng):
    A = np.asarray(spec["A"]); T = spec["T"]
    t, k, cause, par = [], [], [], []
    for i in range(D):
        n = rng.poisson(spec["m"][i] * T)
        for x in rng.uniform(0, T, n):
            t.append(x); k.append(i); cause.append(0); par.append(-1)
    front = list(range(len(t)))
    while front:
        nxt = []
        for e in front:
            j = k[e]
            for i in range(D):
                nc = rng.poisson(A[i, j])
                for dl in lomax(rng, spec["c"][j], spec["g"][j], nc):
                    if t[e] + dl < T:
                        t.append(t[e] + dl); k.append(i); cause.append(1); par.append(e); nxt.append(len(t) - 1)
        front = nxt
    t = np.asarray(t); k = np.asarray(k); cause = np.asarray(cause)
    # charting of interventions
    al = np.sort(t[k < 2])
    ch = spec["chart"]
    rec = t.copy()
    iv = np.where(k == 2)[0]
    rt = rng.uniform(0, 1, len(iv)) < ch["w"]
    d0 = np.where(rt, rng.uniform(0, ch["rt"], len(iv)), rng.uniform(ch["lo"], ch["hi"], len(iv)))
    x = t[iv] + d0
    deferred = np.zeros(len(iv), bool)
    for n, xx in enumerate(x):
        p = np.searchsorted(al, xx, side="right") - 1          # last alarm at or before xx
        if p >= 0 and xx - al[p] < Q:
            # walk forward to the end of the busy stretch
            e = al[p] + Q
            q = p + 1
            while q < len(al) and al[q] < e:
                e = al[q] + Q; q += 1
            x[n] = e; deferred[n] = True
    rec[iv] = x
    keep = rec < T
    return t[keep], np.round(rec[keep], 3), k[keep], cause[keep], deferred, keep


def main():
    out = Path(sys.argv[1]); name = sys.argv[2]
    spec = SPECS[name]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else spec["seed"]
    rng = np.random.default_rng(seed)
    t, rec, k, cause, deferred, keep = simulate(spec, rng)
    out.mkdir(parents=True, exist_ok=True)
    order = np.lexsort((k, rec))
    aud = (rng.uniform(0, 1, len(t)) < AUDIT) & (k == 2)
    np.savez(out / f"{name}_s{seed}.npz", true=t[order], rec=rec[order], type=k[order], cause=cause[order], T=spec["T"],
             audit=aud[order])
    A = np.asarray(spec["A"])
    frac = [float(np.mean(cause[k == i] == 1)) for i in range(D)]
    truth = dict(A=spec["A"], rho=float(max(abs(np.linalg.eigvals(A)))), frac=frac,
                 n=[int((k == i).sum()) for i in range(D)], deferred_share=float(deferred.mean()))
    (out / f"{name}_s{seed}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(name, seed, truth)


if __name__ == "__main__":
    main()
