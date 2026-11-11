"""edge_1 with one edge property relaxed at a time (dev only): which property drives the reference's error?"""
import copy, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tasks" / "task-392762" / "solution" / "evidence"))
import edge_specs  # noqa: E402  (registers edge/edge_1 in generate_data.SPECS)
G = edge_specs.G
base = G.SPECS["edge/edge_1"]
var = {"f_count": dict(antic=dict(base["antic"], mu=2.2)),            # geometric var 7.04 (generated max)
       "f_lead": dict(antic=dict(base["antic"], a=2.0, b=3.0)),        # leads beta(2, 3)
       "f_kernel": dict(c=[5, 5, 5]),
       "f_level": dict(level=dict(form="jump", sd=.6, tau=2400))}
root = Path(sys.argv[1])
for name, ch in var.items():
    sp = copy.deepcopy(base); sp.update(ch); G.SPECS["edge/" + name] = sp
    for k in (0, 1):
        r = G.run_one("edge/" + name, root / f"{name}_k{k}", k)
        print(name, k, r["n_trades"], np.round(r["anticipatory_fraction"], 3))
