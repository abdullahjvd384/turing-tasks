"""Estimator-free statistics of what each realisation's coarsened record loses: share of all errors, of triggered errors and
of parents of logged errors that fell in outages; share suppressed; the largest number of errors inside one outage.
usage (repo root): python dev/task-393474/evidence/outage_exposure.py"""
import json, sys
import numpy as np
sys.path.insert(0, "tasks/task-393474/tests")
import generate_data as G

def stats(spec, rng):
    sim = G.simulate(spec, rng)
    typ, par, rec, sup, trig = sim["types"], sim["parent"], sim["rec"], sim["suppressed"], sim["trig"]
    out = ~rec & ~sup
    logged_children = rec & (par >= 0)
    parent_out = out[par[logged_children]]
    # errors per outage
    t = sim["times"]; per = [int(((t >= a) & (t < b)).sum()) for a, b in sim["outages"]]
    # the realised count of children of errors that fell in outages (lost cascade mass)
    child_of_out = (par >= 0) & out[np.maximum(par, 0)]
    return dict(n=int(len(typ)), out_share=float(out.mean()), trig_out_share=float(out[trig].mean()),
                parent_out_share=float(parent_out.mean()), child_of_outage_share=float(child_of_out.mean()),
                sup_share=float(sup.mean()), max_per_outage=max(per) if per else 0, n_outages=len(per),
                mean_per_outage=float(np.mean(per)) if per else 0.0)

rows = []
for name, spec in G.SPECS.items():
    rows.append((name, stats(spec, np.random.default_rng(spec["seed"]))))
draft = dict(G.SPECS["hidden/dataset_5"], c=12, g=.7, outage_frac=.13)
rows.append(("DRAFT hidden_5 seed 7415", stats(draft, np.random.default_rng(7415))))
for rep in range(2):
    rows.append((f"DRAFT hidden_5 fresh {rep}", stats(draft, np.random.default_rng(1_000_003 * (rep + 1) + 7415))))
hdr = f"{'realisation':28s} {'out':>6s} {'trig_out':>8s} {'par_out':>7s} {'child_of_out':>12s} {'sup':>6s} {'n_out':>5s} {'mean/out':>8s} {'max/out':>7s}"
print(hdr)
for n, r in rows:
    print(f"{n:28s} {r['out_share']:6.3f} {r['trig_out_share']:8.3f} {r['parent_out_share']:7.3f} {r['child_of_outage_share']:12.3f} {r['sup_share']:6.3f} {r['n_outages']:5d} {r['mean_per_outage']:8.1f} {r['max_per_outage']:7d}")
json.dump(dict(rows), open("dev/task-393474/evidence/outage_exposure.json", "w"), indent=1)
