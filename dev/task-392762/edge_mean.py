"""edge_1 at the anticipation-mean bound 2.5 (and 2.2), level at / off its bounds (dev only)."""
import copy, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tasks" / "task-392762" / "solution" / "evidence"))
import edge_specs  # noqa: E402
G = edge_specs.G
base = G.SPECS["edge/edge_1"]
var = {"m25": dict(antic=dict(base["antic"], mu=2.5)),
       "m25lev": dict(antic=dict(base["antic"], mu=2.5), level=dict(form="jump", sd=.6, tau=2400)),
       "m22lev": dict(antic=dict(base["antic"], mu=2.2), level=dict(form="jump", sd=.6, tau=2400))}
for name, ch in var.items():
    sp = copy.deepcopy(base); sp.update(ch); G.SPECS["edge/" + name] = sp
    for k in (0, 1):
        r = G.run_one("edge/" + name, Path(sys.argv[1]) / f"{name}_k{k}", k)
        print(name, k, r["n_trades"], np.round(r["anticipatory_fraction"], 3))
