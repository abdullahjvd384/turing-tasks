"""Monte Carlo calibration for #392870: re-simulate each spec with fresh seeds and fit every
estimator. Rows are appended to calibration_runs.jsonl (finished (spec, rep) pairs are skipped).

usage: python calibrate.py <reps> [spec ...]
"""
import importlib.util
import json
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "provenance"))
sys.path.insert(0, str(HERE))
import generate_data as GD  # noqa: E402

ESTIMATORS = ["oracle", "sieve_coarse", "hist_density", "three_positions", "smooth_profile", "flat_risk", "joint_curve", "naive",
              "uniform_stay", "cond_lognormal", "cond_aic"]
import os
if os.environ.get("CAL_EST"):
    ESTIMATORS = os.environ["CAL_EST"].split(",")
OUT = HERE / os.environ.get("CAL_OUT", "calibration_runs.jsonl")


def oracle_module():
    spec = importlib.util.spec_from_file_location("oracle_core", ROOT / "tasks/task-392870/solution/estimate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.modules["oracle_core"] = m
    return m


def job(args):
    name, rep = args
    O = oracle_module()
    import controls as C
    seed = 9_000_000 + 1000 * list(GD.SPECS).index(name) + rep
    tr = GD.truth(GD.SPECS[name])
    row = dict(spec=name, rep=rep, seed=seed, truth=tr, est={}, sec={})
    with tempfile.TemporaryDirectory() as td:
        GD.write_dataset(Path(td), GD.SPECS[name], seed)
        for est in ESTIMATORS:
            t0 = time.time()
            if est == "oracle":
                med, q = C._reference(td)
            else:
                med, q = C.METHODS[est](td)
            row["est"][est] = [float(med), float(q)]
            row["sec"][est] = round(time.time() - t0, 1)
    return row


if __name__ == "__main__":
    reps = int(sys.argv[1])
    # default: the hidden parameter sets only (the tolerance rule and the trap table use only these)
    specs = sys.argv[2:] or [k for k in GD.SPECS if k.startswith("hidden_")]
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["spec"], r["rep"]))
    tasks = [(s, r) for r in range(reps) for s in specs if (s, r) not in done]
    print(f"{len(tasks)} jobs", flush=True)
    with mp.Pool(int(os.environ.get("CAL_PROCS", "3"))) as pool, open(OUT, "a") as fh:
        for row in pool.imap_unordered(job, tasks):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            t = row["truth"]
            print(row["spec"], row["rep"], " ".join(f"{k}={v[0]-t['median']:+.2f}/{v[1]-t['q95']:+.2f}"
                                                     for k, v in row["est"].items()), flush=True)
