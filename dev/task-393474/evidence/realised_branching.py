"""Estimator-free admissibility check of a hidden realisation: the realised branching matrix (offspring counted from the
simulation's parent labels: entry [i][j] = number of type-i errors directly triggered by type-j errors / number of type-j
errors that occurred) against the generating matrix A, for every shipped set, the design's first realisation of hidden_5
and fresh realisations. usage (repo root): python dev/task-393474/evidence/realised_branching.py"""
import json, sys
import numpy as np
sys.path.insert(0, "tasks/task-393474/tests")
import generate_data as G

def realised(spec, rng):
    sim = G.simulate(spec, rng)
    typ, par = sim["types"], sim["parent"]
    D = 3; cnt = np.zeros((D, D)); n = np.bincount(typ, minlength=D).astype(float)
    ch = par >= 0
    np.add.at(cnt, (typ[ch], typ[par[ch]]), 1.0)
    Ar = cnt / n[None, :]
    A = np.asarray(spec["A"], float)
    rho = lambda M: float(np.max(np.abs(np.linalg.eigvals(M))))
    return dict(maxA=float(np.abs(Ar - A).max()), rho_real=rho(Ar), rho=rho(A), drho=rho(Ar) - rho(A), n=int(len(typ)),
                n_logged=int(sim["rec"].sum()))

rows = []
for name, spec in G.SPECS.items():
    rows.append((name + " (shipped seed)", realised(spec, np.random.default_rng(spec["seed"]))))
draft = dict(G.SPECS["hidden/dataset_5"], c=12, g=.7, outage_frac=.13)
rows.append(("DRAFT hidden_5 (shipped seed 7415)", realised(draft, np.random.default_rng(draft["seed"]))))
for rep in range(2):
    rows.append((f"DRAFT hidden_5 fresh rep {rep}", realised(draft, np.random.default_rng(1_000_003 * (rep + 1) + draft["seed"]))))
    rows.append((f"hidden/dataset_5 fresh rep {rep}", realised(G.SPECS["hidden/dataset_5"], np.random.default_rng(1_000_003 * (rep + 1) + 7415))))
print(f"{'realisation':40s} {'max|A_real-A|':>13s} {'rho_real':>8s} {'rho':>6s} {'drho':>7s} {'n_occ':>6s} {'n_log':>6s}")
for name, r in rows:
    print(f"{name:40s} {r['maxA']:13.3f} {r['rho_real']:8.3f} {r['rho']:6.3f} {r['drho']:+7.3f} {r['n']:6d} {r['n_logged']:6d}")
json.dump({n: r for n, r in rows}, open("dev/task-393474/evidence/realised_branching.json", "w"), indent=1)
