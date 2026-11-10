"""Realised facts for the premise table: delays, daily shape, co-evoked rates, call counts (validation realisations)."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404488" / "tests"))
import generate_data as G  # noqa: E402

def lomax_q(c, g, d, q):
    z = 1.0 - (1.0 + (G.L_CUT - d) / c) ** (-g)
    return d + c * ((1.0 - q * z) ** (-1.0 / g) - 1.0)

rows = []
for name, s in G.SPECS.items():
    med = [(lomax_q(c, g, G.D_CON, .5), lomax_q(c, g, G.D_HET, .5)) for c, g in zip(s["c"], s["g"])]
    night = [math.exp(-k) / np.i0(k) for k in s["amp"]]
    peakr = [math.exp(2 * k) for k in s["amp"]]
    hour = [math.exp(k * 2 * math.pi / 24) for k in s["amp"]]
    tag = name.replace("dev/dataset_", "k1_dev_").replace("hidden/dataset_", "k1_hidden_")
    tr = json.load(open(Path(__file__).parents[1] / "val" / tag / "truth.json"))
    nb = np.asarray(tr["n_by_species"]) / G.N_DAYS
    ex = np.asarray(tr["n_by_species"]) * (1 - np.asarray(tr["response_fraction"]) - np.asarray(tr["coevoked_share"]))
    stim = s["cm"]["p"] * ex.sum() / G.N_DAYS
    print(f"{name:17s} calls/day/species {nb.min():.0f}-{nb.max():.0f}  median delay con {min(m[0] for m in med):.1f}-{max(m[0] for m in med):.1f} s"
          f" het {min(m[1] for m in med):.1f}-{max(m[1] for m in med):.1f} s  night/mean {min(night):.3f}-{max(night):.3f}"
          f" peak/night {min(peakr):.0f}-{max(peakr):.0f} hour ratio <= {max(hour):.2f}  co-evoked stimuli/day {stim:.0f}"
          f" resp frac {min(tr['response_fraction']):.3f}-{max(tr['response_fraction']):.3f} co-ev share {min(tr['coevoked_share']):.3f}-{max(tr['coevoked_share']):.3f}")
