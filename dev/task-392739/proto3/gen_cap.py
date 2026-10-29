"""Feasibility bench for v2 candidate D: testing-lab capacity. The infection tree is simulated as in v1 (detection does
not change transmission). Then every infection is processed in onset order: it is detected by tracing (prob pi_trace)
only if its infector was CONFIRMED, otherwise / additionally by symptoms (pi_symptom); a detected case with onset on day
d is confirmed if fewer than K_d detected cases of day d were confirmed before it (first come, first served), otherwise
its specimen is not processed: it appears only in the day's unprocessed count, and nobody is traced from it.

Files: cases.csv (onset, age_group, imported) of confirmed cases; lab.csv (day, capacity, unprocessed);
surveillance.json (days, pi_symptom, pi_trace).

usage: python gen_cap.py <out dir> <capacity factor> [days]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_data_v1 as G  # noqa: E402


def tree(spec, rng):
    A = G.matrix(spec)
    tim, grp, par = [], [], []
    for a, b, lev in G.level_path(rng, spec["level"]):
        for i in range(G.K):
            n = rng.poisson(spec["mu"][i] * lev * (b - a))
            tim.extend(rng.uniform(a, b, n))
            grp.extend([i] * n)
            par.extend([-1] * n)
    frontier = list(range(len(tim)))
    scale = G.SERIAL_MEAN / G.SERIAL_SHAPE
    while frontier:
        nxt = []
        for p in frontier:
            for i in range(G.K):
                m = rng.poisson(A[i, grp[p]])
                for tc in tim[p] + rng.gamma(G.SERIAL_SHAPE, scale, m):
                    if tc < G.DAYS:
                        tim.append(float(tc))
                        grp.append(i)
                        par.append(p)
                        nxt.append(len(tim) - 1)
        frontier = nxt
    return np.asarray(tim), np.asarray(grp), np.asarray(par), A


def observe(tim, par, cap, ps, pt, rng):
    n = len(tim)
    order = np.argsort(tim, kind="stable")
    u_sym, u_tr = rng.random(n), rng.random(n)
    det = np.zeros(n, bool)
    conf = np.zeros(n, bool)
    used = np.zeros(len(cap), int)
    unproc = np.zeros(len(cap), int)
    for v in order:
        p = par[v]
        d_ = (p >= 0 and conf[p] and u_tr[v] < pt) or u_sym[v] < ps
        if not d_:
            continue
        det[v] = True
        day = int(tim[v])
        if used[day] < cap[day]:
            used[day] += 1
            conf[v] = True
        else:
            unproc[day] += 1
    return det, conf, unproc


def capacity(rng, days, base):
    d = np.arange(int(days))
    dow = (d + rng.integers(7)) % 7
    return np.maximum(1, np.round(base * np.where(dow >= 5, 0.6, 1.0) * rng.uniform(0.85, 1.15, len(d)))).astype(int)


BENCH = {f"c{k}": dict(G.SPECS[f"hidden_{k}"], seed=990 + k) for k in range(1, 6)}

if __name__ == "__main__":
    out, fac = Path(sys.argv[1]), float(sys.argv[2])
    truth = {}
    for name, spec in BENCH.items():
        rng = np.random.default_rng(spec["seed"])
        tim, grp, par, A = tree(spec, rng)
        # capacity scale from the uncapped detection rate (pilot pass, same tree, separate stream)
        det0, _, _ = observe(tim, par, np.full(int(G.DAYS), 10 ** 9), spec["pi_symptom"], spec["pi_trace"],
                             np.random.default_rng(spec["seed"] + 7))
        cap = capacity(rng, G.DAYS, fac * det0.sum() / G.DAYS)
        det, conf, unproc = observe(tim, par, cap, spec["pi_symptom"], spec["pi_trace"], rng)
        imp = par < 0
        onset = np.round(tim * 24.0) / 24.0
        o = np.argsort(tim, kind="stable")
        o = o[conf[o]]
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "cases.csv").write_text("onset,age_group,imported\n" + "".join(
            f"{onset[v]:.4f},{grp[v]},{int(imp[v])}\n" for v in o), newline="\n")
        (d / "lab.csv").write_text("day,capacity,unprocessed\n" + "".join(
            f"{k},{cap[k]},{unproc[k]}\n" for k in range(len(cap))), newline="\n")
        (d / "surveillance.json").write_text(json.dumps({"days": G.DAYS, "pi_symptom": spec["pi_symptom"],
                                                          "pi_trace": spec["pi_trace"]}) + "\n", newline="\n")
        truth[name] = float(max(abs(np.linalg.eigvals(A))))
        print(name, "R", round(truth[name], 3), "infections", len(tim), "uncapped detected", int(det0.sum()),
              "detected", int(det.sum()), "confirmed", int(conf.sum()), "unprocessed", int(unproc.sum()),
              f"({unproc.sum() / det.sum():.0%})", "busy days", int((unproc > 0).sum()), flush=True)
    (out / "truth.json").write_text(json.dumps(truth, indent=1) + "\n", newline="\n")
