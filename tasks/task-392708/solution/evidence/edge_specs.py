"""Class-edge datasets (reference run once each; edge_stress.txt). The stated level class at its edges:
  edge_jump   hidden_1 with a Markov-jump level at SD = 0.8 x mean (log-sd 0.703) and mean spacing 1200 s, so
              corr(L(t), L(t+u)) = exp(-u / 1200), touching 1 - u / 1200 at u = 0
  edge_logou  hidden_2 with a log-OU level at SD = 0.8 x mean and tau = 1200 kappa(0.703) (slope 1/1200 at 0)
  edge_store  hidden_6 with the hardest stored storage rule of the family (300-s segments, kmin 14) on a
              quieter record (base rates x 0.9), so that fewer segments (about 25 %) are stored
usage: python edge_specs.py OUT_DIR NAME
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import generate_data as g  # noqa: E402

SD = float(np.sqrt(np.log(1.0 + 0.8 ** 2)))            # log-sd with SD / mean = 0.8
KAPPA = SD ** 2 * np.exp(SD ** 2) / (np.exp(SD ** 2) - 1.0)
EDGE = {
    "edge_jump": dict(copy.deepcopy(g.SPECS["hidden/dataset_1"]), seed=70891,
                      level=dict(form="jump", sd=SD, tau=1200.0)),
    "edge_logou": dict(copy.deepcopy(g.SPECS["hidden/dataset_2"]), seed=70892,
                       level=dict(form="logou", sd=SD, tau=float(1200.0 * KAPPA))),
    "edge_store": dict(copy.deepcopy(g.SPECS["hidden/dataset_6"]), seed=70893,
                       m=[x * 0.9 for x in g.SPECS["hidden/dataset_6"]["m"]]),
}

if __name__ == "__main__":
    out, name = Path(sys.argv[1]), sys.argv[2]
    spec = EDGE[name]
    ts, sp, kept, rec = g.make(spec)
    g.write_dataset(out, spec, ts, sp, kept)
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    print(name, rec["n_calls"], round(rec["stored_share_segments"], 3), round(rec["spectral_radius"], 3))
