"""Re-fit the narrowed reference (candidates: none / arrival+departure factors) on the six hidden files
and on the 60 calibration seeds; compare with the stored v3c reference estimates."""
import importlib.util, json, multiprocessing as mp, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1] / "provenance"))
import generate_data as GD
TESTS = ROOT / "tasks/task-382876/tests/data"

def ref():
    sp = importlib.util.spec_from_file_location("ref_new", ROOT / "tasks/task-382876/solution/estimate.py")
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

def fit_dir(dd, prefix=""):
    E = ref()
    st = json.loads((dd / f"{prefix}study.json").read_text())
    raw = np.loadtxt(dd / f"{prefix}cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    d = E.LineList(raw[:, 1], raw[:, 2], raw[:, 3], st["study_end_day"])
    med, q = E.fit(d, st["last_departure_day"])
    return float(med), float(q), str(E.selected)

def job(a):
    kind, name, rep, seed = a
    if kind == "hidden":
        return a, fit_dir(TESTS / name, "hidden_")
    with tempfile.TemporaryDirectory() as td:
        GD.write_dataset(Path(td), GD.SPECS[name], seed)
        return a, fit_dir(Path(td))

if __name__ == "__main__":
    old = {(r["spec"], r["rep"]): r for r in map(json.loads, open(HERE.parent / "calibration_runs.jsonl"))}
    jobs = [("hidden", f"hidden_{i}", None, None) for i in range(1, 7)]
    jobs += [("cal", s, rep, r["seed"]) for (s, rep), r in sorted(old.items())]
    out = open(HERE / "recheck_ref.jsonl", "w")
    with mp.Pool(4) as p:
        for a, (med, q, sel) in p.imap_unordered(job, jobs):
            row = dict(kind=a[0], spec=a[1], rep=a[2], est=[med, q], selected=sel)
            if a[0] == "cal":
                o = old[(a[1], a[2])]
                row["old"] = o["est"]["oracle"]; row["truth"] = o["truth"]
            out.write(json.dumps(row) + "\n"); out.flush()
            print(json.dumps(row), flush=True)
