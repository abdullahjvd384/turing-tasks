"""Spec validation for the unknown-eps1 design (before fixing shipped seeds).
Per hidden spec x realisation: reference error; joint profile certificate (eps1 values with joint chi2 within
6.0 of the minimum, i.e. log-likelihood within 3.0, and the range of the target over them); shortcuts:
AAA in the contrast with eps1 guessed at the geometric midpoint of the stated range, AAA with the true eps1
(isolates the crux), Bruggeman with (fraction, depolarisation, eps1) all fitted."""
import sys, json, tempfile, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tasks/task-392739/tests"), str(ROOT / "tasks/task-392739/solution"), str(ROOT / "dev/task-392739/proto")]
import generate_data as G, predict as P
from estimators_proto import aaa
from validate_specs import brug

def run(name, seed):
    spec = dict(G.SPECS[name], seed=seed); G.SPECS["_v"] = spec
    ph, csv, q, tr = G.make("_v")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); (d / "phases.json").write_text(json.dumps(ph)); (d / "spectrum.csv").write_text(csv); (d / "query.json").write_text(json.dumps(q))
        sys.argv = ["p", "--data-dir", td, "--output", str(d / "o.json")]; t0 = time.time(); P.main(); dt = time.time() - t0
        ref = json.loads((d / "o.json").read_text())
    data = np.loadtxt(csv.splitlines()[1:], delimiter=","); om = 2 * np.pi * data[:, 0]
    Y = {"sigma_xx": data[:, 1] + 1j * data[:, 2], "sigma_yy": data[:, 3] + 1j * data[:, 4]}
    g2 = ph["sigma2"] + 1j * om * ph["eps2"]; z = P.z_grid(); s1 = ph["sigma1"]; k2 = q["sigma2_dc"] / s1; s_dc = 1 / (1 - k2)
    # joint profile over eps1
    grid = spec["eps1_r"] * np.linspace(0.85, 1.15, 61); prof = []
    for e in grid:
        g1 = s1 + 1j * om * e * G.EPS0; s = 1 / (1 - g2 / g1); f = {k: P.fit_measure(s, y / g1, z) for k, y in Y.items()}
        prof.append((sum(c for _, c in f.values()), {k: s1 * (1 - np.sum(mu / (s_dc - z))) / tr[k] - 1 for k, (mu, _) in f.items()}))
    cmin = min(c for c, _ in prof); inside = [(e, p) for e, (c, p) in zip(grid, prof) if c <= cmin + 6.0]
    row = {"spec": name, "seed": seed, "eps1_r": spec["eps1_r"], "ref_seconds": round(dt, 1),
           "profile_eps1": [min(e for e, _ in inside) / spec["eps1_r"], max(e for e, _ in inside) / spec["eps1_r"]],
           "profile_edge_in_grid": bool(inside[0][0] == grid[0] or inside[-1][0] == grid[-1])}
    mid = np.sqrt(P.EPS1_RANGE[0] * P.EPS1_RANGE[1])
    for k, y in Y.items():
        T = tr[k] / s1
        res = {"reference": ref[k] / tr[k] - 1,
               "profile_target": [min(p[k] for _, p in inside), max(p[k] for _, p in inside)]}
        for lab, e in (("aaa_midguess", mid), ("aaa_true_eps1", spec["eps1_r"])):
            g1 = s1 + 1j * om * e * G.EPS0; res[lab] = aaa(g2 / g1, y / g1, tol=3 * G.NOISE)(k2)[0].real / T - 1
        def r_br(p):
            f, Ld, e = p; g1 = s1 + 1j * om * e * G.EPS0; m = brug((f, Ld), g2 / g1) * g1
            return np.concatenate([(m - y).real, (m - y).imag]) / np.tile(np.abs(y), 2)
        pb = least_squares(r_br, [0.5, 0.5, mid], bounds=([0.01, 0.01, 3.0], [0.99, 0.99, 8.0])).x
        res["bruggeman_eps1_fit"] = brug(pb[:2], k2)[0].real / T - 1
        row[k] = res
    return row

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for name in G.HIDDEN:
        for i in range(n):
            print(json.dumps(run(name, G.SPECS[name]["seed"] + 1000 * i)), flush=True)
