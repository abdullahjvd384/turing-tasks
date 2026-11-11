"""Per specification: response mass beyond 300 s per evoking species, expected responses per seet call (column sums
of A weighted by the caller probabilities, times the silenced kernel mass integral psi(s) g_j(s) ds over one freeze),
and those responses as a share of all calls of the shipped hidden file (first generation) (premise table / README).
usage: python premise_extra.py   (PYTHONPATH=tests)"""
import json
from pathlib import Path

import numpy as np

import generate_data as G

root = Path(G.__file__).resolve().parent
gt = json.loads((root / "data" / "ground_truth.json").read_text())
s = np.linspace(0.0, G.KW, 48001)
for name, sp in G.SPECS.items():
    A = np.asarray(sp["A"]); w = np.asarray(sp["alarm"]["w"]) / np.sum(sp["alarm"]["w"])
    beyond, per = [], 0.0
    for j, (c, g) in enumerate(zip(sp["c"], sp["g"])):
        F = 1.0 - (1.0 + G.KW / c) ** (-g)
        beyond.append(round(float(((1.0 + 300.0 / c) ** (-g) - (1.0 + G.KW / c) ** (-g)) / F), 3))
        dens = (g / c) * (1.0 + s / c) ** (-(1.0 + g)) / F
        mass = float(np.trapz(G.recovery(s + G.LATENCY, sp["sil"]) * dens, s))
        per += w[j] * A[:, j].sum() * mass
    if name.startswith("hidden"):
        t = gt[name.split("/")[1].replace("dataset_", "hidden_")]
    else:
        t = None
    share = f"{per * t['n_seet'] / t['n_calls']:.4f}" if t else "n/a (no shipped truth for development files)"
    print(f"{name} response mass beyond 300 s per evoking species {beyond} | expected responses per seet call "
          f"{per:.3f} | as share of all calls {share}")
