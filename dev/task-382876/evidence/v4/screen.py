"""v4 screening of candidate hidden designs for #382876 (finite-sample identifiability, CLAUDE.md rule).

For a candidate set of hidden specifications (candidates.py), generate the hidden line lists with the task's
generator into cand_<name>/tests/data, stage the current reference (tasks/task-382876/solution/estimate.py, every
factor of the stated 6 + 6 class free), and run dev/shared/profile_quantiles.py on each file at the given
tolerances. Also checks every stated restriction of the relative risk (floor 1/20, factors 1 from day 6 on).

usage: python screen.py <candidate> <tol_median> <tol_q95> [hidden_k ...]
"""
import json
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TASK = REPO / "tasks" / "task-382876"
sys.path.insert(0, str(REPO / "dev" / "task-382876" / "provenance"))
sys.path.insert(0, str(REPO / "dev" / "shared"))
sys.path.insert(0, str(HERE))
import generate_data as G                                       # noqa: E402
import profile_quantiles as P                                   # noqa: E402
import candidates as C                                          # noqa: E402


def floor_ok(spec):
    """min/max of kappa over every (days since arrival, days until departure) of stays of 1-21 days."""
    vals = []
    for L in range(1, 22):
        k = np.arange(L)
        vals.extend(G.exposure_factor(spec, k, L - 1 - k))
    vals = np.asarray(vals)
    ex = spec["exposure"]
    six = all(len(ex.get(s, [])) <= 6 for s in ("arrival", "departure"))
    return vals.min() / vals.max(), six


def stage(cand, names):
    root = HERE / f"cand_{cand}"
    (root / "solution").mkdir(parents=True, exist_ok=True)
    shutil.copy(TASK / "solution" / "estimate.py", root / "solution" / "estimate.py")
    data = root / "tests" / "data"
    gt = json.loads((data / "ground_truth.json").read_text()) if (data / "ground_truth.json").exists() else {}
    specs = C.CANDIDATES[cand]
    for name in names:
        spec = specs[name]
        ratio, six = floor_ok(spec)
        assert ratio >= 1 / 20 and six, f"{name}: relative risk outside the stated class ({ratio:.4f}, {six})"
        G.write_dataset(data / name, spec, spec["seed"], prefix="hidden_")
        gt[name] = G.truth(spec)
        n = sum(1 for _ in open(data / name / "hidden_cases.csv")) - 1
        raw = np.loadtxt(data / name / "hidden_cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        print(f"{name}: {n} cases, one-day stays {int(np.sum(raw[:, 1] == raw[:, 2]))}, min/max kappa {ratio:.3f}, "
              f"truth {gt[name]}", flush=True)
    (data / "ground_truth.json").write_text(json.dumps(gt, indent=1, sort_keys=True) + "\n")
    return root


def reference(root):
    R = P.reference(root)

    def load_data(data, prefix=""):
        data = Path(data)
        study = json.loads((data / f"{prefix}study.json").read_text())
        T, TB = int(study["study_end_day"]), int(study["last_departure_day"])
        raw = np.loadtxt(data / f"{prefix}cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        return R.LineList(raw[:, 1], raw[:, 2], raw[:, 3], T), TB

    R.load_data = load_data
    return R


def one(job):
    root, name, tol_m, tol_q = job
    R = reference(root)
    P.reference = lambda task: R
    t0 = time.time()
    name, worst, text = P.one((root, name, tol_m, tol_q, None))
    return name, worst, text + f"\n   ({time.time() - t0:.0f} s)"


if __name__ == "__main__":
    cand, tol_m, tol_q = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    names = sys.argv[4:] or sorted(C.CANDIDATES[cand])
    root = stage(cand, names)
    lines, ok = [], True
    with Pool(min(3, len(names))) as pool:
        for name, worst, text in pool.imap_unordered(one, [(str(root), n, tol_m, tol_q) for n in names]):
            print(text, flush=True)
            lines.append(text)
            ok &= worst >= 3.0
    summary = "ALL FILES PASS" if ok else "SOME FILES FAIL"
    print(summary)
    (root / f"profile_{tol_m}_{tol_q}.log").write_text("\n".join(sorted(lines)) + "\n" + summary + "\n", encoding="utf-8")
