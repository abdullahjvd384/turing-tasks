"""Profile likelihood of the scored quantiles on #382876's hidden line lists (rule in CLAUDE.md, "Finite-sample
identifiability of every hidden file"), using dev/shared/profile_quantiles.py with the #382876 reference.

The reference has no load_data(); it is added here. SPAN sets how many visit positions get a free relative-risk
factor (the first SPAN days counted from arrival and the last SPAN days counted back from departure); every factor
is free, no model selection.

usage: python profile_quantiles_382876.py <span> [hidden_k ...]
       writes logs/profile_quantiles_span<span>.log next to this file"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if HERE.parent.name == "solution":                              # shipped copy: <task>/solution/evidence
    TASK = HERE.parents[1]
else:                                                           # author's repository: dev/task-382876/evidence
    TASK = HERE.parents[2] / "tasks" / "task-382876"
    sys.path.insert(0, str(HERE.parents[1] / "shared"))
import profile_quantiles as P                                   # noqa: E402

import os
TOL_M, TOL_Q = float(os.environ.get("TOL_M", "0.25")), float(os.environ.get("TOL_Q", "0.50"))


def reference_with_loader(span):
    R = P.reference(TASK)
    R.SPAN = span

    def load_data(data, prefix=""):
        data = Path(data)
        study = json.loads((data / f"{prefix}study.json").read_text())
        T, TB = int(study["study_end_day"]), int(study["last_departure_day"])
        raw = np.loadtxt(data / f"{prefix}cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        return R.LineList(raw[:, 1], raw[:, 2], raw[:, 3], T), TB

    R.load_data = load_data
    return R


def one(job):
    span, name = job
    R = reference_with_loader(span)
    P.reference = lambda task: R                                # the shared script's own loader
    return P.one((str(TASK), name, TOL_M, TOL_Q, None))


if __name__ == "__main__":
    span = int(sys.argv[1])
    names = sys.argv[2:] or sorted(json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text()))
    lines, ok = [], True
    with Pool(min(3, len(names))) as pool:
        for name, worst, text in pool.imap(one, [(span, n) for n in names]):
            print(text, flush=True)
            lines.append(text)
            ok &= worst >= 3.0
    summary = ("ALL FILES PASS: every boundary point (truth +- tolerance) is at least 3.0 units worse than the best fit"
               if ok else "SOME FILES FAIL: a boundary point is within 3.0 units of the best fit")
    print(summary)
    head = (f"Profile likelihood of the scored quantiles on the hidden line lists of task-382876 (tolerances: median "
            f"{TOL_M}, 95th percentile {TOL_Q}); reference model with a free relative-risk factor for each of the "
            f"first {span} and last {span} visit days (no model selection).")
    ((HERE / "logs") if (HERE / "logs").is_dir() else HERE).joinpath(f"profile_quantiles_span{span}.log").write_text(
        head + "\n\n" + "\n".join(lines) + "\n\n" + summary + "\n", encoding="utf-8")
