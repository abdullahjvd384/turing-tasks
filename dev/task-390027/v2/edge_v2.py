"""Class-edge probes of the v2 trigger layer (reference only). usage: edge_v2.py OUT BASE CASE SEED
  edgeA: active/idle sessions at the stated edge: mean active 135 s, idle 2100 s (corr time 127 s vs the bound 120 s,
         SD/mean = sqrt(2100/135) = 3.94 vs the bound 4)
  edgeB: a smooth trigger rate (not active/idle): a log-normal jump process (fresh value every exponential 600 s,
         log-sd 1.0, mean 1: SD/mean 1.31) and concentrated lag laws beta(40, 40) on 0-1 / 2-3 / 4-5 s"""
import copy, importlib.util, json, sys
from pathlib import Path
import numpy as np
spec_ = importlib.util.spec_from_file_location("G", str(Path(__file__).resolve().parents[3] / "tasks/task-390027/tests/generate_data.py"))
G = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(G)
out, base, case, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
spec = copy.deepcopy(G.SPECS[base])
if case == "edgeA":
    spec["shock"].update(on=135.0, off=2100.0)
else:
    spec["shock"]["lag"] = {0: ("beta", {"a": 40.0, "b": 40.0}, 0.0, 1.0), 1: ("beta", {"a": 40.0, "b": 40.0}, 2.0, 3.0),
                            2: ("beta", {"a": 40.0, "b": 40.0}, 4.0, 5.0)}
    def smooth_times(rng, sh):
        t0, t1 = -G.SHOCK_W, G.RECORD_S; t = t0; out_ = []
        while t < t1:
            d = rng.exponential(600.0); v = np.exp(rng.normal() - 0.5)
            b = min(t + d, t1); out_.append(rng.uniform(t, b, rng.poisson(sh["nu"] * v * (b - t)))); t += d
        return np.sort(np.concatenate(out_))
    G.trigger_times = smooth_times
sim = G.simulate(spec, np.random.default_rng(seed))
o = Path(out); G.write_record(o, sim[0], sim[1]); rec = G.truth_record(spec, *sim)
rec["shock"] = str(rec["shock"]); (o / "truth.json").write_text(json.dumps(rec, indent=1))
print(o.name, rec["n_trades"], np.round(rec["shock_fraction"], 3))
