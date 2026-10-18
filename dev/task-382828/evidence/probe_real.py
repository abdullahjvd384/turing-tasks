"""Errors of the reference and of the right-side-only rule (surveillance start ignored) on hidden report files.
usage: python probe_real.py <data_root> <hidden_1> [hidden_2 ...]   (data_root holds hidden_k/ + ground_truth.json)"""
import importlib.util, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("ref", ROOT / "tasks/task-382828/solution/estimate.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
DATA = Path(sys.argv[1])
GT = json.loads((DATA / "ground_truth.json").read_text())


def one(job):
    name, rule = job
    d0 = DATA / name
    st = json.loads((d0 / "hidden_surveillance.json").read_text())
    raw = np.loadtxt(d0 / "hidden_reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    S, T, TB = st["surveillance_start_day"], st["export_day"], st["last_dispatch_day"]
    if rule == "window":
        p, s0 = R.delay_pmf(raw[:, 3], raw[:, 4], S, T), S
    else:
        p, s0 = R.delay_pmf(raw[:, 3], raw[:, 4], -10 ** 6, T), 0
    d = R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], T, p, s0)
    med, q = R.fit(d, TB)
    t = GT[name]
    return f"{name} {rule:6s} median {med - t['median']:+.3f}  q95 {q - t['q95']:+.3f}"


if __name__ == "__main__":
    jobs = [(n, r) for n in sys.argv[2:] for r in ("right", "window")]
    with Pool(3) as pool:
        for line in pool.imap(one, jobs):
            print(line, flush=True)
