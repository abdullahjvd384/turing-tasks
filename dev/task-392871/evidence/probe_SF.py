"""Gradient check (with the portal-start term), claim-delay recovery, and the bias of the two
single-sided shortcuts. usage: python probe_twist.py <spec> <seed>"""
import importlib.util, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev/task-392871/provenance"))
import generate_data as G
spec = importlib.util.spec_from_file_location("ref", ROOT / "tasks/task-392871/solution/estimate.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
name, seed = sys.argv[1], int(sys.argv[2])
import copy, json; G.SPECS[name] = copy.deepcopy(G.SPECS[name]); G.SPECS[name]["S"] = int(sys.argv[3]); G.SPECS[name]["force"] = json.loads(sys.argv[4])
s = G.SPECS[name]; t = G.truth(s); S, T, TB = s["S"], s["T"], s["TB"]
with tempfile.TemporaryDirectory() as td:
    G.write_dataset(Path(td), s, seed)
    raw = np.loadtxt(Path(td) / "claims.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
p_true = np.asarray(s["delay_probs"], float); p_true /= p_true.sum()
p_two = R.delay_pmf(raw[:, 3], raw[:, 4], S, T)
p_right = R.delay_pmf(raw[:, 3], raw[:, 4], -10**6, T)          # ignores the portal start
print(f"{name} seed {seed}: n={len(raw)}  max|p-p_true| two-sided {np.abs(p_two - p_true).max():.3f}, right-only {np.abs(p_right - p_true).max():.3f}", flush=True)
d = R.ClaimList(raw[:, 1], raw[:, 2], raw[:, 3], T, p_two, S)
rng = np.random.default_rng(0)
Fv = np.sort(rng.random(d.G)); h = rng.random(d.G) + 0.5; pos = d.pos_all[[0, 2]]; th = np.array([0.3, -0.2])
_, _, dF, _ = R.neg_loglik(d, h, Fv, th, pos)
err = 0
for j in rng.choice(d.G, 5, replace=False):
    e = np.zeros(d.G); e[j] = 1e-6
    fd = (R.neg_loglik(d, h, Fv + e, th, pos)[0] - R.neg_loglik(d, h, Fv - e, th, pos)[0]) / 2e-6
    err = max(err, abs(fd - dF[j]) / max(1.0, abs(fd)))
print(f"   gradient check: max relative error {err:.1e}", flush=True)
for label, p, s0 in (("reference (two-sided window)", p_two, S), ("right side only (ignores S)", p_right, 0),
                     ("failure-day truncation", np.array([1.0]), 0)):
    d = R.ClaimList(raw[:, 1], raw[:, 2], raw[:, 3], T, p, s0)
    med, q = R.fit(d, TB)
    print(f"   {label:30s}: median {med - t['median']:+.3f}  q95 {q - t['q95']:+.3f}  structure {R.selected}", flush=True)
