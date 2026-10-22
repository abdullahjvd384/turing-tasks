"""Prototype generator for the hardened design (dev only).

Extends tests/generate_data.py's cohort with two optional structures:
  * frailty: patient-level factor Z_i multiplying the worsening intensities q12 and q23
             (spec["frailty"] = (values, probs), mean 1);
  * trigger: after each worsening (1->2, 2->3) the patient books an urgent visit with probability p,
             after a gamma(shape, mean) delay; any visit before it cancels it, a worsening while one is
             pending does not add a second (spec["trigger"] = (p, shape, mean)).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tasks" / "task-393492" / "tests"))
import generate_data as G  # noqa: E402


def simulate(spec, seed=None):
    rng = np.random.default_rng(spec["seed"] if seed is None else seed)
    q12, q21, q23, q32 = spec["q"]
    d1, d2, d3 = spec["d"]
    lam = np.asarray(spec["lam"], float)
    gform, gmax = spec["g_form"], G.G_MAX[spec["g_form"]]
    E = G.emission(spec["e"])
    fv, fp = spec.get("frailty", ((1.0,), (1.0,)))
    trig = spec.get("trigger")
    visits, patients = [], []
    for p in range(spec["n"]):
        z = float(rng.choice(fv, p=fp))
        r12, r23 = q12 * z, q23 * z
        out = np.array([r12 + d1, q21 + r23 + d2, q32 + d3])
        cens = rng.uniform(*spec["cens"])
        x = int(rng.choice(3, p=spec["pi0"]))
        t, last = 0.0, 0.0
        visits.append((p, 0.0, int(rng.choice(3, p=E[x])) + 1))
        pend = np.inf
        died = 0
        while True:
            tj = t + rng.exponential(1.0 / out[x])
            tv = t + rng.exponential(1.0 / (lam[x] * gmax))
            tn = min(tj, tv, pend)
            if tn >= cens:
                t = cens
                break
            if pend <= tj and pend <= tv:            # urgent visit
                t = pend
                visits.append((p, t, int(rng.choice(3, p=E[x])) + 1))
                last, pend = t, np.inf
                continue
            if tv < tj:
                t = tv
                if rng.uniform() < G.g_fun(gform, t - last) / gmax:
                    visits.append((p, t, int(rng.choice(3, p=E[x])) + 1))
                    last, pend = t, np.inf
                continue
            t = tj
            if x == 0:
                nx = 1 if rng.uniform() < r12 / out[0] else -1
            elif x == 1:
                u = rng.uniform() * out[1]
                nx = 0 if u < q21 else (2 if u < q21 + r23 else -1)
            else:
                nx = 1 if rng.uniform() < q32 / out[2] else -1
            if nx < 0:
                died = 1
                break
            if trig is not None and nx > x and not np.isfinite(pend) and rng.uniform() < trig[0]:
                pend = t + rng.gamma(trig[1], trig[2] / trig[1])
            x = nx
        patients.append((p, t, died))
    return visits, patients


def write(spec, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    visits, patients = simulate(spec)
    with open(out / "visits.csv", "w", newline="\n") as fh:
        fh.write("patient,time,condition\n")
        prev = None
        for p, t, c in visits:
            tt = round(t, 3)
            if prev is not None and prev[0] == p and tt <= prev[1]:
                tt = round(prev[1] + 0.001, 3)
            fh.write(f"{p},{tt:.3f},{c}\n")
            prev = (p, tt)
    lastv = {}
    for p, t, c in visits:
        lastv[p] = t
    with open(out / "patients.csv", "w", newline="\n") as fh:
        fh.write("patient,exit,died\n")
        for p, t, died in patients:
            fh.write(f"{p},{max(round(t, 3), round(lastv[p], 3) + 0.001):.3f},{died}\n")
    return len(visits)
