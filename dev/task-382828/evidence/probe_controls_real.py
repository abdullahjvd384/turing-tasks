"""Errors of control methods (controls.py) on the real hidden claim files, run locally without the time limit.
usage: python probe_controls_real.py <method> <hidden_k> [<method> <hidden_k> ...]"""
import json, shutil, sys, tempfile
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "tasks/task-382828/tests/data"
GT = json.loads((DATA / "ground_truth.json").read_text())


def one(job):
    method, name = job
    sys.path.insert(0, str(HERE))
    import controls
    with tempfile.TemporaryDirectory() as td:
        for f in ("reports.csv", "surveillance.json", "nursery.json"):
            shutil.copy(DATA / name / f"hidden_{f}", Path(td) / f)
        med, q = controls.METHODS[method](td)
    t = GT[name]
    return f"{method:15s} {name}: median {med - t['median']:+.3f}  q95 {q - t['q95']:+.3f}"


if __name__ == "__main__":
    a = sys.argv[1:]
    with Pool(3) as pool:
        for line in pool.imap_unordered(one, list(zip(a[::2], a[1::2]))):
            print(line, flush=True)
