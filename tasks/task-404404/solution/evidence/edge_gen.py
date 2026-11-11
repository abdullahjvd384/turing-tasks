"""Edge-of-class probes of the stated classification-error class and kernels (README Identifiability), seed + 7000:
  hi_<b>    eps = 0.25 on all three instruments, kap = 0.95, stay probability 0.7 (largest errors, strongest links,
            fewest cross-instrument follow-on trades allowed by the instruction)
  lo_<b>    eps = 0.05 on all three instruments, kap = 0.4 (smallest errors, weakest links)
  tiedhi_5  as hi, and the opposite-side delay densities equal to the same-side ones (nothing separates the two
            response sides in time)
on the hidden_2 and hidden_5 specifications. usage: python edge_gen.py <out_dir>"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / "tests"))
import generate_data as G  # noqa: E402

out = Path(sys.argv[1])
cases = {"hi_2": ("hidden/dataset_2", dict(eps=[0.25] * 3, kap=0.95, stay=0.7), False),
         "hi_5": ("hidden/dataset_5", dict(eps=[0.25] * 3, kap=0.95, stay=0.7), False),
         "lo_2": ("hidden/dataset_2", dict(eps=[0.05] * 3, kap=0.4, stay=None), False),
         "tiedhi_5": ("hidden/dataset_5", dict(eps=[0.25] * 3, kap=0.95, stay=0.7), True)}
for tag, (base, mod, tied) in cases.items():
    spec = copy.deepcopy(G.SPECS[base])
    spec["eps"], spec["kap"] = mod["eps"], mod["kap"]
    if mod["stay"] is not None:
        spec["burst"]["mix"] = G.leg_matrix(mod["stay"])
    if tied:
        spec["cO"], spec["gO"] = list(spec["cS"]), list(spec["gS"])
    sim = G.simulate(spec, np.random.default_rng(spec["seed"] + 7000))
    d = out / f"edge_{tag}"
    G.write_record(d, sim[0], sim[1], sim[2])
    (d / "truth.json").write_text(json.dumps(G.truth_record(spec, *sim), indent=1))
    print(d.name, len(sim[0]))
