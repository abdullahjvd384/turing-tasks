"""Monte Carlo calibration for #381775: re-simulate each hidden spec with fresh seeds and fit every
estimator. Rows are appended to the output file (finished (spec, rep) pairs are skipped).

usage: python calibrate.py <rep_from> <rep_to> [spec ...]
env:   CAL_EST  comma list of estimators (default: the reference and the positive variants)
       CAL_OUT  output file name in this directory (default calibration_runs.jsonl)
       CAL_PROC number of processes (default 3)
"""
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "provenance"))
sys.path.insert(0, str(HERE))
import generate_data as GD  # noqa: E402

if os.environ.get("EXTRA_SPECS"):                      # candidate structures, appended after the shipped
    for _m in os.environ["EXTRA_SPECS"].split(","):   # specs so that their indices (seeds) stay
        GD.SPECS.update(importlib.import_module(_m).SPECS)

ESTIMATORS = os.environ.get("CAL_EST", "oracle,ref_lite,ref_hq,grid_g").split(",")
OUT = HERE / os.environ.get("CAL_OUT", "calibration_runs.jsonl")
HIDDEN = [k for k in GD.SPECS if k.startswith("hidden_")]


def oracle_module():
    spec = importlib.util.spec_from_file_location("oracle_core", ROOT / "tasks/task-381775/solution/estimate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.modules["oracle_core"] = m
    return m


def job(args):
    name, rep = args
    oracle_module()
    import controls as C
    seed = 9_000_000 + 1000 * list(GD.SPECS).index(name) + rep
    row = dict(spec=name, rep=rep, seed=seed, truth=GD.truth(GD.SPECS[name])["mean_effect"], est={}, sec={})
    with tempfile.TemporaryDirectory() as td:
        GD.write_dataset(Path(td), GD.SPECS[name], seed)
        for est in ESTIMATORS:
            t0 = time.time()
            value = C._reference(td) if est == "oracle" else C.METHODS[est](td)
            row["est"][est] = float(value)
            row["sec"][est] = round(time.time() - t0, 1)
    return row


if __name__ == "__main__":
    r0, r1 = int(sys.argv[1]), int(sys.argv[2])
    specs = sys.argv[3:] or HIDDEN
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["spec"], r["rep"]))
    tasks = [(s, r) for r in range(r0, r1) for s in specs if (s, r) not in done]
    print(f"{len(tasks)} jobs, estimators {ESTIMATORS}", flush=True)
    t0 = time.time()
    with mp.Pool(int(os.environ.get("CAL_PROC", "3"))) as pool, open(OUT, "a", encoding="utf-8", newline="\n") as fh:
        for i, row in enumerate(pool.imap_unordered(job, tasks), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"[{i}/{len(tasks)} {time.time() - t0:.0f}s]", row["spec"], row["rep"],
                  " ".join(f"{k}={v - row['truth']:+.3f}({row['sec'][k]:.0f}s)" for k, v in row["est"].items()),
                  flush=True)
