"""Realised facts for the premise table (revision 5): specifications + validation realisations k5 and k6."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404488" / "tests"))
import generate_data as G  # noqa: E402
VAL = Path(__file__).parents[1] / "val"


def cdf(s, c, g, d):
    if s <= d:
        return 0.0
    z = 1.0 - (1.0 + (G.L_CUT - d) / c) ** (-g)
    return min((1.0 - (1.0 + (s - d) / c) ** (-g)) / z, 1.0)


def q(c, g, d, p):
    z = 1.0 - (1.0 + (G.L_CUT - d) / c) ** (-g)
    return d + c * ((1.0 - p * z) ** (-1.0 / g) - 1.0)


R = {k: [] for k in ["cpd", "ntot", "medc", "medh", "h2", "h60", "c5", "c60", "diag", "hsum", "rho", "f", "cms",
                     "stim", "vx", "vy", "cr"]}
for name, s in G.SPECS.items():
    for c, g in zip(s["c"], s["g"]):
        R["medc"].append(q(c, g, G.D_CON, .5)); R["medh"].append(q(c, g, G.D_HET, .5))
        R["h2"].append(cdf(2.0, c, g, G.D_HET)); R["h60"].append(1 - cdf(60.0, c, g, G.D_HET))
        R["c5"].append(cdf(5.0, c, g, G.D_CON)); R["c60"].append(1 - cdf(60.0, c, g, G.D_CON))
    A = np.asarray(s["A"]); R["diag"] += list(np.diag(A)); R["hsum"] += list(A.sum(0) - np.diag(A))
    R["rho"].append(max(abs(np.linalg.eigvals(A))))
    tag = name.replace("dev/dataset_", "dev_").replace("hidden/dataset_", "hidden_")
    for k in (5, 6):
        tr = json.load(open(VAL / f"k{k}_{tag}" / "truth.json"))
        nb = np.asarray(tr["n_by_species"]); R["cpd"] += list(nb / G.N_DAYS); R["ntot"].append(nb.sum())
        R["f"] += tr["response_fraction"]; R["cms"] += tr["coevoked_share"]
        ex = nb * (1 - np.asarray(tr["response_fraction"]) - np.asarray(tr["coevoked_share"]))
        R["stim"].append(s["cm"]["p"] * ex.sum() / G.N_DAYS)
        R["vx"].append(tr["salience_variance"][0]); R["vy"].append(tr["salience_variance"][1])
        R["cr"].append(tr["salience_correlation"])
for k, v in R.items():
    v = np.asarray(v, float)
    print(f"{k:5s} {v.min():.3f} - {v.max():.3f}")
