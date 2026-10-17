"""Gradient check of the ticket-day normaliser, then: does ignoring the ticket rule (truncating on the
activation day, the #382876 default) bias the dormancy quantiles? usage: python probe_twist.py <spec> <seed>"""
import importlib.util, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev/task-392870/provenance"))
import generate_data as G
spec = importlib.util.spec_from_file_location("ref", ROOT / "tasks/task-392870/solution/estimate.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
name, seed = sys.argv[1], int(sys.argv[2])
import copy; G.SPECS[name] = copy.deepcopy(G.SPECS[name]); G.SPECS[name]["T"] = int(sys.argv[3])
s = G.SPECS[name]; t = G.truth(s)
with tempfile.TemporaryDirectory() as td:
    G.write_dataset(Path(td), s, seed)
    raw = np.loadtxt(Path(td) / "tickets.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
p_hat = R.delay_pmf(raw[:, 3], raw[:, 4], s["T"])
p_true = np.asarray(s["delay_probs"], float); p_true /= p_true.sum()
print(f"{name} seed {seed}: n={len(raw)}, max |p_hat - p_true| = {np.abs(p_hat - p_true).max():.3f}", flush=True)
d = R.TicketList(raw[:, 1], raw[:, 2], raw[:, 3], s["T"], p_hat)
# finite-difference check of dF on a random F, h and theta
rng = np.random.default_rng(0)
Fv = np.sort(rng.random(d.G)); h = rng.random(d.G) + 0.5; pos = d.pos_all[[0, 2]]; th = np.array([0.3, -0.2])
nll, dh, dF, dth = R.neg_loglik(d, h, Fv, th, pos)
for j in rng.choice(d.G, 4, replace=False):
    e = np.zeros(d.G); e[j] = 1e-6
    fd = (R.neg_loglik(d, h, Fv + e, th, pos)[0] - R.neg_loglik(d, h, Fv - e, th, pos)[0]) / 2e-6
    print(f"   dF[{j}] analytic {dF[j]:+.5e}  finite-diff {fd:+.5e}", flush=True)
for label, p in (("reference (ticket rule)", p_hat), ("ignores ticket rule", np.array([1.0]))):
    d = R.TicketList(raw[:, 1], raw[:, 2], raw[:, 3], s["T"], p)
    med, q = R.fit(d, s["TB"])
    print(f"   {label:24s}: median {med - t['median']:+.3f}  q95 {q - t['q95']:+.3f}  structure {R.selected}", flush=True)
