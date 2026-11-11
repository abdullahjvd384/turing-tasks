"""Second edge probe (README Identifiability): the stated class tightened after edge_gen.py's eps = 0.25 / kap = 0.95
corner missed R_imb on the hidden_2 specification (edge_stress.txt): eps = 0.23 on all three instruments, kap = 0.92,
stay probability 0.7, hidden_2 specification, seeds + 7000 and + 8000; and the original corner with seed + 8000.
usage: python edge_gen2.py <out_dir>"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / "tests"))
import generate_data as G  # noqa: E402

out = Path(sys.argv[1])
for tag, eps, kap, off in (("t23_2a", 0.23, 0.92, 7000), ("t23_2b", 0.23, 0.92, 8000), ("hi_2b", 0.25, 0.95, 8000)):
    spec = copy.deepcopy(G.SPECS["hidden/dataset_2"])
    spec["eps"], spec["kap"] = [eps] * 3, kap
    spec["burst"]["mix"] = G.leg_matrix(0.7)
    sim = G.simulate(spec, np.random.default_rng(spec["seed"] + off))
    d = out / f"edge_{tag}"
    G.write_record(d, sim[0], sim[1], sim[2])
    (d / "truth.json").write_text(json.dumps(G.truth_record(spec, *sim), indent=1))
    print(d.name, len(sim[0]))
