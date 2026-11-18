"""Stage the v3 calibration data (dev): hidden k0 = the shipped files, k1-k3 fresh realisations (seed + 1000 k), the
three class-edge specifications k0-k3, the development files. usage: python stage.py"""
import json, shutil, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-404488"
sys.path.insert(0, str(TASK / "tests")); sys.path.insert(0, str(TASK / "solution" / "evidence"))
import generate_data as G
import edge_specs as ES
D = HERE / "data"
gt = json.loads((TASK / "tests/data/ground_truth.json").read_text())
dt = json.loads((HERE.parent / "dev_truth.json").read_text())
for h in range(1, 7):
    o = D / f"hidden_{h}_k0"; o.mkdir(parents=True, exist_ok=True)
    shutil.copy(TASK / f"tests/data/hidden_{h}/hidden_trades.csv", o / "trades.csv")
    shutil.copy(TASK / f"tests/data/hidden_{h}/hidden_record.csv", o / "record.csv")
    (o / "truth.json").write_text(json.dumps(gt[f"hidden_{h}"], indent=1))
    for k in (1, 2, 3):
        r = G.run_one(f"hidden/dataset_{h}", D / f"hidden_{h}_k{k}", k); print(f"hidden_{h} k{k}", r["n_trades"], flush=True)
for i in (1, 2, 3):
    o = D / f"dev_{i}"; o.mkdir(parents=True, exist_ok=True)
    for f in ("trades.csv", "record.csv"):
        shutil.copy(TASK / f"environment/data/dataset_{i}/{f}", o / f)
    (o / "truth.json").write_text(json.dumps(dt[f"dataset_{i}"], indent=1))
G.SPECS.update(ES.EDGE)
for name in ES.EDGE:
    for k in range(4):
        r = G.run_one(name, D / f"{name}_k{k}", k); print(name, k, r["n_trades"], round(r["spectral_radius"], 3), flush=True)
