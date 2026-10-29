"""Feasibility bench for v2 candidate: unflagged importations driven by a published travel volume V(t) times a hidden
persistent factor eta(t) (mean 1). Tracing-dependent detection as in v1. Writes cases.csv (onset, age_group) and
travel.csv (day, volume) per dataset.

usage: python gen_v.py <out dir> [mu scale]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_data_v1 as G  # noqa: E402


def travel(rng, days):
    d = np.arange(int(days))
    season = 1 + 0.35 * np.sin(2 * np.pi * d / 365.25 + rng.uniform(0, 2 * np.pi))
    dow = (d + rng.integers(7)) % 7
    week = np.where(dow >= 4, 1.6, 0.6)                    # Fri-Sun peaks
    hol = np.ones(len(d))
    for y in range(int(days // 365) + 1):
        for _ in range(3):
            s = int(y * 365 + rng.uniform(0, 355))
            hol[s:s + 10] *= 2.0
    v = season * week * hol
    return np.round(v / v.mean(), 4)


def eta_path(rng, level):
    """Hidden persistent factor, mean 1, per day (same families as v1's level)."""
    seg = G.level_path(rng, level)
    out = np.empty(int(np.ceil(G.DAYS)))
    for a, b, lev in seg:
        out[int(np.floor(a)):int(np.ceil(b))] = lev
    return out


def simulate(spec):
    rng = np.random.default_rng(spec["seed"])
    A = G.matrix(spec)
    V = travel(rng, G.DAYS)
    eta = eta_path(rng, spec["level"])
    tim, grp = [], []
    for day in range(len(V)):
        for i in range(G.K):
            n = rng.poisson(spec["mu"][i] * V[day] * eta[day])
            tim.extend(day + rng.uniform(0, 1, n))
            grp.extend([i] * n)
    n_imported = len(tim)
    det = list(rng.random(len(tim)) < spec["pi_symptom"])
    p_traced = spec["pi_trace"] + (1 - spec["pi_trace"]) * spec["pi_symptom"]
    frontier = list(range(len(tim)))
    scale = G.SERIAL_MEAN / G.SERIAL_SHAPE
    while frontier:
        nxt = []
        for p in frontier:
            for i in range(G.K):
                m = rng.poisson(A[i, grp[p]])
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
    return tim[o], grp[o], det[o], imp[o], A, V


BENCH = {f"v{k}": dict(G.SPECS[f"hidden_{k}"], seed=950 + k) for k in range(1, 6)}
import os
if os.environ.get("ETA_FAST"):                 # hidden factor at the serial-interval time scale (days)
    FAST = {"v1": ("switch", 4.0, 0.6), "v2": ("ar", 5.0, 0.55), "v3": ("switch", 6.0, 0.65), "v4": ("ar", 3.0, 0.6),
            "v5": ("switch", 8.0, 0.6)}
    BENCH = {k: dict(v, level=FAST[k]) for k, v in BENCH.items()}
if os.environ.get("ETA_SD"):                   # diagnostic: override the hidden factor strength
    BENCH = {k: dict(v, level=(v["level"][0], v["level"][1], float(os.environ["ETA_SD"]))) for k, v in BENCH.items()}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    truth = {}
    for name, spec in BENCH.items():
        spec = dict(spec, mu=tuple(scale * m for m in spec["mu"]))
        tim, grp, det, imp, A, V = simulate(spec)
        onset = np.round(tim[det] * 24.0) / 24.0
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "cases.csv").write_text("onset,age_group\n" + "".join(f"{t:.4f},{g}\n" for t, g in zip(onset, grp[det])),
                                     newline="\n")
        (d / "travel.csv").write_text("day,volume\n" + "".join(f"{k},{v}\n" for k, v in enumerate(V)), newline="\n")
        (d / "expected_imports.csv").write_text("day,g0,g1,g2\n" + "".join(
            f"{k},{spec['mu'][0] * v:.4f},{spec['mu'][1] * v:.4f},{spec['mu'][2] * v:.4f}\n" for k, v in enumerate(V)),
            newline="\n")
        (d / "surveillance.json").write_text(json.dumps({"days": G.DAYS, "pi_symptom": spec["pi_symptom"],
                                                          "pi_trace": spec["pi_trace"]}) + "\n", newline="\n")
        truth[name] = float(max(abs(np.linalg.eigvals(A))))
        print(name, "R", round(truth[name], 3), "infections", len(tim), "detected", int(det.sum()),
              "imports (det)", int((det & imp).sum()), flush=True)
    (out / "truth.json").write_text(json.dumps(truth, indent=1) + "\n", newline="\n")
