"""Outage facts of the shipped datasets, from the generator's own simulation (parent labels).
usage: python outage_facts.py  -> prints one row per dataset (also written to logs/v11/outage_facts.txt)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-393448" / "tests"))
import generate_data as G

rows = []
for name, spec in G.SPECS.items():
    sim = G.simulate(spec, np.random.default_rng(spec["seed"]))
    rec, sup, par, typ = sim["rec"], sim["suppressed"], sim["parent"], sim["types"]
    out = ~rec & ~sup
    has = par >= 0
    pidx = np.maximum(par, 0)
    out_par = rec & has & out[pidx]
    sup_par = rec & has & sup[pidx]
    otime = sum(b - a for a, b in sim["outages"]) / (G.N_DAYS * G.SESSION)
    # f shortfall if every child of an outage alarm were read as background
    f_true = np.array([sim["trig"][rec & (typ == i)].mean() for i in range(G.D)])
    f_drop = np.array([(rec & (typ == i) & has & ~out[pidx]).sum() / (rec & (typ == i)).sum() for i in range(G.D)])
    rows.append(f"{name:17s} outage_time={otime:.3f} in_outages={int(out.sum()):5d} recorded={int(rec.sum()):6d} "
                f"rec_with_outage_parent={int(out_par.sum()):4d} ({out_par.sum() / rec.sum():.3f}) "
                f"rec_with_suppressed_parent={int(sup_par.sum()):5d} ({sup_par.sum() / rec.sum():.3f}) "
                f"max_f_drop_if_outage_children_read_as_background={np.max(f_true - f_drop):.3f}")
txt = "\n".join(rows)
print(txt)
(Path(__file__).parent / "logs" / "v11" / "outage_facts.txt").write_text(txt + "\n", encoding="utf-8")
