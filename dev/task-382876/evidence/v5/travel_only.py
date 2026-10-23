"""Fit the reference with the arrival-day and departure-day factors always free (no selection) on
the actual hidden files; print errors."""
import json, sys, time
from pathlib import Path
import multiprocessing as mp
import numpy as np
sys.path.insert(0, ".")
TESTS = Path("../../../../tasks/task-382876/tests/data")
def job(name):
    import est_old as E
    E.CANDIDATES = ((0, 2),)
    tr = json.loads((TESTS / "ground_truth.json").read_text())[name]
    st = json.loads((TESTS / name / "hidden_study.json").read_text())
    raw = np.loadtxt(TESTS / name / "hidden_cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    d = E.LineList(raw[:, 1], raw[:, 2], raw[:, 3], st["study_end_day"])
    t0 = time.time()
    r = E.fit_structure(d, st["last_departure_day"], (0, 2))
    return name, round(r[1] - tr["median"], 3), round(r[2] - tr["q95"], 3), np.round(list(r[3]["theta"].values()), 2).tolist(), round(time.time() - t0)
if __name__ == "__main__":
    with mp.Pool(3) as p:
        for row in p.imap(job, [f"hidden_{i}" for i in range(1, 7)]):
            print(row, flush=True)
