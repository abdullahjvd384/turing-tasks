"""Feasibility bench for v2 candidate C: forward AND backward contact tracing (directed percolation on the infection
tree). Each infection is symptom-detected with pi_symptom (seed); each transmission edge is open forward (infector ->
infectee) with pi_trace and backward (infectee -> infector) with pi_back, independently; the detected set is everything
reachable from a seed through open edges in their direction. pi_back = 0 reproduces v1 exactly in law.

usage: python gen_bt.py <out dir> <pi_back>
"""
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-392739" / "tests"))
import generate_data as G  # noqa: E402


def simulate(spec, pb):
    rng = np.random.default_rng(spec["seed"])
    A = G.matrix(spec)
    tim, grp, par = [], [], []
    for a, b, lev in G.level_path(rng, spec["level"]):
        for i in range(G.K):
            n = rng.poisson(spec["mu"][i] * lev * (b - a))
            tim.extend(rng.uniform(a, b, n))
            grp.extend([i] * n)
            par.extend([-1] * n)
    n_imported = len(tim)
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
    n = len(tim)
    par = np.asarray(par)
    seed = rng.random(n) < spec["pi_symptom"]
    fwd = rng.random(n) < spec["pi_trace"]          # edge into node c from its infector, open forward
    bwd = rng.random(n) < pb                        # same edge, open backward
    kids = [[] for _ in range(n)]
    for c in range(n):
        if par[c] >= 0:
            kids[par[c]].append(c)
    det = seed.copy()
    dq = deque(np.flatnonzero(seed))
    while dq:
        v = dq.popleft()
        for c in kids[v]:
            if fwd[c] and not det[c]:
                det[c] = True
                dq.append(c)
        p = par[v]
        if p >= 0 and bwd[v] and not det[p]:
            det[p] = True
            dq.append(p)
    tim, grp = np.asarray(tim), np.asarray(grp)
    imp = np.arange(n) < n_imported
    o = np.argsort(tim, kind="stable")
    return tim[o], grp[o], det[o], imp[o], A


BENCH = {f"t{k}": dict(G.SPECS[f"hidden_{k}"], seed=970 + k) for k in range(1, 6)}

if __name__ == "__main__":
    out, pb = Path(sys.argv[1]), float(sys.argv[2])
    truth = {}
    for name, spec in BENCH.items():
        tim, grp, det, imp, A = simulate(spec, pb)
        onset = np.round(tim[det] * 24.0) / 24.0
        rows = ["onset,age_group,imported"] + [f"{t:.4f},{g},{int(m)}" for t, g, m in zip(onset, grp[det], imp[det])]
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "cases.csv").write_text("\n".join(rows) + "\n", newline="\n")
        (d / "surveillance.json").write_text(json.dumps({"days": G.DAYS, "pi_symptom": spec["pi_symptom"],
                                                          "pi_trace": spec["pi_trace"]}) + "\n", newline="\n")
        truth[name] = float(max(abs(np.linalg.eigvals(A))))
        print(name, "R", round(truth[name], 3), "infections", len(tim), "detected", int(det.sum()),
              "share", round(det.mean(), 3), "imports det", int((det & imp).sum()), "of", int(imp.sum()), flush=True)
    (out / "truth.json").write_text(json.dumps(truth, indent=1) + "\n", newline="\n")
