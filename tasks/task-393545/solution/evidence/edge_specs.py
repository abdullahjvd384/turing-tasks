"""Class-edge datasets for the stated model (identifiability at the edge of the class, not only on the generated
sets). Written into <dev>/stage/kedge/edge_<i>/ (spikes.csv, blocks.csv, artifacts.csv) with truth in
<dev>/stage/kedge/truth_edge.json. Uses tests/generate_data.py unchanged plus one efficacy form that the generator
never uses but the stated class allows:
  latest: e = 1 - U (1 - a / T) with a the age of the neuron's latest earlier spike (1 if a >= T): only the latest
          spike matters (adding an older spike changes nothing, a newer one lowers e; e rises between spikes).
edge_1: resource form at the depth and horizon edges (U 0.85-0.9, T 470-499 ms, so e = 1 only just after 500 ms
        of silence), latency and time constant at both bounds (d = 2, 4, 2 ms; tau = 1.5, 6, 6 ms), level
        correlation exactly at the stated bound (dwell 420 ms), self-coupling at its 0.8 bound, supercritical rho(A) 1.17.
edge_2: latest-spike form (U 0.7-0.8, T 450-499), d = (4, 2, 3) ms, tau = (6, 1.5, 3.3) ms, dwell 420 ms, a
        feed-forward A with zero entries.
usage: python edge_specs.py <task_dir> <dev_dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

task, dev = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("gd", task / "tests" / "generate_data.py")
gd = importlib.util.module_from_spec(spec); spec.loader.exec_module(gd)

_orig = gd.Efficacy.at_spike


def at_spike(self, t):
    if self.form == "latest":
        p = self.par
        a = t - self.tl
        self.tl = t
        return 1.0 if a >= p["T"] else 1.0 - p["U"] * (1.0 - a / p["T"])
    return _orig(self, t)


gd.Efficacy.at_spike = at_spike

EDGE = {
    "edge_1": dict(seed=901, lev_sd=0.7, dwell=420, A=[[.80, .30, .00], [.25, .75, .20], [.10, .30, .80]],
                   lat=[2, 4, 2], tau=[1.5, 6, 6], m=[0.8, 0.8, 0.8], depth=[3, 3, 3], skew=[.5, -.5, 0], art_frac=.08,
                   form="resource", dep=[dict(U=.9, T=499), dict(U=.85, T=470), dict(U=.9, T=490)]),
    "edge_2": dict(seed=902, lev_sd=0.7, dwell=420, A=[[.60, .00, .00], [.45, .55, .00], [.00, .40, .50]],
                   lat=[4, 2, 3], tau=[6, 1.5, 3.3], m=[1.6, 1.2, 1.2], depth=[2, 4, 3], skew=[0, .6, -.6], art_frac=.06,
                   form="latest", dep=[dict(U=.8, T=499), dict(U=.8, T=499), dict(U=.7, T=450)]),
}
truth = {}
for name, sp in EDGE.items():
    sim = gd.simulate(sp, np.random.default_rng(sp["seed"]))
    gd.write_dataset(dev / "stage" / "kedge" / name, sim)
    truth[name] = gd.truth_record(sp, sim)
    r = truth[name]
    print(f"{name}: recorded={r['n_recorded']} rho={r['spectral_radius']:.3f} rho_eff={r['effective_spectral_radius']:.3f} "
          f"mean eff={np.round(r['mean_efficacy_at_spikes'], 3).tolist()} f={np.round(r['evoked_fraction'], 3).tolist()}")
(dev / "stage" / "kedge" / "truth_edge.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
