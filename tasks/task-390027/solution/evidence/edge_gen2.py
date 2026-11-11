"""Edge probe of the UNIMODAL lag class (README Identifiability (iv)): the widest-spread unimodal law on [0, 5] s,
a point mass at 0 with probability 1/3 plus a uniform law on [0, 5] s with probability 2/3 (variance 25/9, the
maximum for a unimodal law on an interval), on the hidden_2 and hidden_5 specifications, seed + 7000.
usage: python edge_gen2.py <out_dir>"""
import copy, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tasks" / "task-390027" / "tests"))
import generate_data as G
orig = G.window_draw
def draw(rng, kind, law, lo, hi, n):
    if kind != "mixunif":
        return orig(rng, kind, law, lo, hi, n)
    x = rng.uniform(lo, hi, n)
    return np.where(rng.uniform(0.0, 1.0, n) < 1.0 / 3.0, lo, x)
G.window_draw = draw
out = Path(sys.argv[1])
for base in ("hidden/dataset_2", "hidden/dataset_5"):
    spec = copy.deepcopy(G.SPECS[base]); spec["shock"]["lag"] = "mixunif"
    sim = G.simulate(spec, np.random.default_rng(spec["seed"] + 7000))
    d = out / f"edge_{base[-1]}mixu"
    G.write_record(d, sim[0], sim[1])
    (d / "truth.json").write_text(json.dumps(G.truth_record(spec, *sim), indent=1))
    print(d.name, len(sim[0]))
