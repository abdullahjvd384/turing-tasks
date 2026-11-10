"""Byte-identical working copies of the shipped datasets for fits outside the verifier (never uploaded):
dev/task-404488/shipped/hidden_k/{calls.csv, record.csv, truth.json} from tests/data (hidden_* files, ground_truth.json)
and dev/task-404488/shipped/dataset_k/ from environment/data and dev/task-404488/dev_truth.json.
usage: python make_shipped.py"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-404488"
OUT = HERE.parent / "shipped"
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
for k in range(1, 7):
    d = OUT / f"hidden_{k}"; d.mkdir(parents=True, exist_ok=True)
    for name in ("calls.csv", "record.csv"):
        shutil.copyfile(TASK / "tests" / "data" / f"hidden_{k}" / f"hidden_{name}", d / name)
    (d / "truth.json").write_text(json.dumps(truth[f"hidden_{k}"], indent=1))
dev = json.loads((HERE.parent / "dev_truth.json").read_text())
for k in range(1, 4):
    d = OUT / f"dataset_{k}"; d.mkdir(parents=True, exist_ok=True)
    for name in ("calls.csv", "record.csv"):
        shutil.copyfile(TASK / "environment" / "data" / f"dataset_{k}" / name, d / name)
    (d / "truth.json").write_text(json.dumps(dev[f"dataset_{k}"], indent=1))
print("written", sorted(p.name for p in OUT.iterdir()))
