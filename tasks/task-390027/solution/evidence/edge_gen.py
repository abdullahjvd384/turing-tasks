"""Edge-of-class probes of the stated trigger-lag law (README Identifiability (iv)): hidden_2 and hidden_5
specifications with the lag law replaced by beta(40, 40) on [0, 5] s (concentrated: siblings nearly simultaneous)
and beta(0.1, 0.1) (split between 0 and 5 s), seed + 7000. usage: python edge_gen.py <out_dir>"""
import copy, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tasks" / "task-390027" / "tests"))
import generate_data as G
out = Path(sys.argv[1])
for base in ("hidden/dataset_2", "hidden/dataset_5"):
    for tag, (a, b) in {"conc": (40.0, 40.0), "split": (0.1, 0.1)}.items():
        spec = copy.deepcopy(G.SPECS[base]); spec["shock"].update(lag="beta", a=a, b=b)
        sim = G.simulate(spec, np.random.default_rng(spec["seed"] + 7000))
        d = out / f"edge_{base[-1]}{tag}"
        G.write_record(d, sim[0], sim[1])
        (d / "truth.json").write_text(json.dumps(G.truth_record(spec, *sim), indent=1))
        print(d.name, len(sim[0]))
