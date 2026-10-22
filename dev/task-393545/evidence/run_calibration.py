"""Calibration: run methods on the shipped hidden files (rep 0) and on fresh replicates of every hidden
spec (rep r >= 1: same parameters, seed + 1000 r). Direct calls (no verifier), one worker process per
job, NUMBA_NUM_THREADS=1 each.

usage: python run_calibration.py OUT.jsonl WORKERS REPS method [method ...]
Jobs already present in OUT.jsonl are skipped (resumable).
"""
import json
import os
import shutil
import sys
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393545"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

TRUTH = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())


def data_dir(spec_name, rep, root):
    """Replicate rep of a hidden spec (rep 0 = the shipped file) and its own truth (v4: the truth depends on the
    replicate's animals, so it is written next to the data by the generator's simulate())."""
    d = Path(root) / f"{spec_name}_r{rep}"
    if (d / "records.csv").exists() and (d / "truth.json").exists():
        return d, json.loads((d / "truth.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    if rep == 0:
        shutil.copy(TASK / "tests" / "data" / spec_name / "hidden_records.csv", d / "records.csv")
        tr = TRUTH[spec_name]
    else:
        spec = dict(G.SPECS[spec_name])
        spec["seed"] = spec["seed"] + 1000 * rep
        text, tr, _ = G.simulate(spec)
        with open(d / "records.csv", "w", newline="\n") as fh:
            fh.write(text)
    (d / "truth.json").write_text(json.dumps(tr))
    return d, tr


def job(args):
    spec_name, rep, method, root = args
    os.environ["NUMBA_NUM_THREADS"] = "1"
    sys.path.insert(0, str(HERE))
    import controls as C
    d, tr = data_dir(spec_name, rep, root)
    t0 = time.time()
    try:
        r = C.METHODS[method](str(d))
        err = {k: round(r[k] / tr[k] - 1, 5) for k in C.KEYS}
    except Exception as exc:               # recorded, never hidden
        r, err = None, repr(exc)
    return {"spec": spec_name, "rep": rep, "method": method, "sec": round(time.time() - t0, 1), "err": err,
            "est": r}


def main():
    out = Path(sys.argv[1])
    workers, reps = int(sys.argv[2]), int(sys.argv[3])
    methods = sys.argv[4:]
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["spec"], r["rep"], r["method"]))
    root = Path(os.environ.get("CAL_TMP", tempfile.gettempdir())) / "cal393545v4"
    root.mkdir(parents=True, exist_ok=True)
    for name in G.SPECS:                       # generate the data once, serially
        if name.startswith("hidden_"):
            for rep in range(reps + 1):
                data_dir(name, rep, root)
    # optional filters: skip_specs.txt (specs to leave out) and only_specs.txt (the only specs to run)
    skip = set((HERE / "skip_specs.txt").read_text().split()) if (HERE / "skip_specs.txt").exists() else set()
    only = set(os.environ.get("ONLY_SPECS", "").split())
    jobs = [(name, rep, m, str(root)) for m in methods for rep in range(reps + 1)
            for name in G.SPECS if name.startswith("hidden_") and (name, rep, m) not in done
            and (name not in skip or name in only) and (not only or name in only)]
    with get_context("spawn").Pool(workers) as pool:
        for rec in pool.imap_unordered(job, jobs):
            print(json.dumps(rec), flush=True)
            with open(out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
