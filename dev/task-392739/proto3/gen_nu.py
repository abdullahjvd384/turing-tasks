"""Feasibility bench for v2 (superspreading): the v1 generator plus a per-infection infectiousness factor nu
(mean 1, variance V, family gamma / lognormal / two-point), multiplying the infection's offspring rates.

usage: python gen_nu.py <out dir>   -> <out>/b<k>/{cases.csv,surveillance.json}, <out>/truth.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_data_v1 as G  # noqa: E402


def draw_nu(rng, fam, V, n):
    if fam == "gamma":
        return rng.gamma(1.0 / V, V, n)
    if fam == "lognormal":
        s2 = np.log1p(V)
        return rng.lognormal(-s2 / 2, np.sqrt(s2), n)
    # two-point: a fraction w of superspreaders with factor a, the rest b; mean 1, variance V
    w = 0.1
    b = 1 - np.sqrt(V * w / (1 - w))           # w(a-1)^2 + (1-w)(b-1)^2 = V with w a + (1-w) b = 1
    a = (1 - (1 - w) * b) / w
    return np.where(rng.random(n) < w, a, b)


def simulate(spec):
    rng = np.random.default_rng(spec["seed"])
    A = G.matrix(spec)
    tim, grp = [], []
    for a, b, lev in G.level_path(rng, spec["level"]):
        for i in range(G.K):
            n = rng.poisson(spec["mu"][i] * lev * (b - a))
            tim.extend(rng.uniform(a, b, n))
            grp.extend([i] * n)
    n_imported = len(tim)
    det = list(rng.random(len(tim)) < spec["pi_symptom"])
    p_traced = spec["pi_trace"] + (1 - spec["pi_trace"]) * spec["pi_symptom"]
    frontier = list(range(len(tim)))
    scale = G.SERIAL_MEAN / G.SERIAL_SHAPE
    while frontier:
        nxt = []
        nus = draw_nu(rng, spec["nu"][0], spec["nu"][1], len(frontier))
        for p, nu in zip(frontier, nus):
            for i in range(G.K):
                m = rng.poisson(nu * A[i, grp[p]])
                if not m:
                    continue
                for tc in tim[p] + rng.gamma(G.SERIAL_SHAPE, scale, m):
                    if tc < G.DAYS:
                        tim.append(float(tc))
                        grp.append(i)
                        det.append(bool(rng.random() < (p_traced if det[p] else spec["pi_symptom"])))
                        nxt.append(len(tim) - 1)
        frontier = nxt
    tim, grp, det = np.asarray(tim), np.asarray(grp), np.asarray(det)
    imp = np.arange(len(tim)) < n_imported
    o = np.argsort(tim, kind="stable")
    return tim[o], grp[o], det[o], imp[o], A


BENCH_SLOW = {
    "b1": dict(G.SPECS["hidden_1"], seed=901, nu=("gamma", 4.0)),
    "b2": dict(G.SPECS["hidden_2"], seed=902, nu=("lognormal", 3.0)),
    "b3": dict(G.SPECS["hidden_3"], seed=903, nu=("twopoint", 4.0)),
    "b4": dict(G.SPECS["hidden_4"], seed=904, nu=("gamma", 2.5)),
    "b5": dict(G.SPECS["hidden_5"], seed=905, nu=("lognormal", 5.0)),
}

import os
FAST = {"b1": ("switch", 4.0, 0.6), "b2": ("ar", 5.0, 0.55), "b3": ("switch", 6.0, 0.65), "b4": ("ar", 3.0, 0.6),
        "b5": ("switch", 8.0, 0.6)}
BENCH = {k: dict(v, seed=v["seed"] + 100, level=FAST[k]) for k, v in BENCH_SLOW.items()} if os.environ.get("ETA_FAST")     else BENCH_SLOW

if __name__ == "__main__":
    out = Path(sys.argv[1])
    truth = {}
    for name, spec in BENCH.items():
        tim, grp, det, imp, A = simulate(spec)
        onset = np.round(tim[det] * 24.0) / 24.0
        rows = ["onset,age_group,imported"] + [f"{t:.4f},{g},{int(m)}" for t, g, m in zip(onset, grp[det], imp[det])]
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "cases.csv").write_text("\n".join(rows) + "\n", newline="\n")
        (d / "surveillance.json").write_text(json.dumps({"days": G.DAYS, "pi_symptom": spec["pi_symptom"],
                                                          "pi_trace": spec["pi_trace"]}) + "\n", newline="\n")
        truth[name] = float(max(abs(np.linalg.eigvals(A))))
        print(name, spec["nu"], "R", truth[name], "infections", len(tim), "detected", int(det.sum()),
              "imported det", int((det & imp).sum()), flush=True)
    (out / "truth.json").write_text(json.dumps(truth, indent=1) + "\n", newline="\n")
