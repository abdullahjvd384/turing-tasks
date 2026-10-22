"""Facts behind the instruction's bounds and the README's numbers (dev only). Writes logs/facts.txt."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393492"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

L = []
gf = G.g_facts()
L.append("max |d ln g / du| per day by form (stated bound 0.25): " + ", ".join(f"{k} {v:.4f}" for k, v in gf.items()))
ff = G.frailty_facts()
L.append("relapse-proneness factor by form (stated: mean 1, 1/4 <= Z <= 4): " +
         ", ".join(f"{k} [{v['lo']:.3f}, {v['hi']:.3f}] mean {v['mean']:.4f}" for k, v in ff.items()))
for name, s in G.SPECS.items():
    pre = "hidden_" if name.startswith("hidden") else ""
    d = TASK / ("tests/data" if pre else "environment/data") / name
    v = pd.read_csv(d / f"{pre}visits.csv")
    p = pd.read_csv(d / f"{pre}patients.csv")
    gaps = v.groupby("patient")["time"].diff().dropna()
    L.append(f"{name}: g={s['g_form']:10s} Z={s['frailty']:8s} beta={s['beta']} delay={s['delay']} d "
             f"patients={len(p)} visits={len(v)} deaths={int(p.died.sum())} "
             f"max misclassification={max(s['e']):.2f} lam3/lam1={s['lam'][2] / s['lam'][0]:.2f} "
             f"median gap={gaps.median():.1f} d, follow-up {p.exit.min():.0f}-{p.exit.max():.0f} d, "
             f"recorded share 1/2/3 = " + "/".join(f"{(v.condition == c).mean():.2f}" for c in (1, 2, 3)))
dev_max = max(len(pd.read_csv(TASK / "environment/data" / n / "visits.csv")) for n in ("dataset_1", "dataset_2", "dataset_3"))
hid = [len(pd.read_csv(TASK / "tests/data" / n / f"hidden_visits.csv")) for n in G.SPECS if n.startswith("hidden")]
L.append(f"largest development dataset: {dev_max} visits; hidden {min(hid)}-{max(hid)} visits, ratio {max(hid) / dev_max:.3f}")
(HERE / "logs" / "facts.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
