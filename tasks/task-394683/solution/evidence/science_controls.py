"""Science negative controls for split-order-reflexivity (estimates computed here once, graded later in the
verifier image by replay).

usage: python science_controls.py --data-dir DIR --output FILE.json --variant NAME
variants
  v393492      #393492's shipped reference (tasks/task-393492/solution/estimate.py): exact bursts with cause
               inheritance, hidden level, no plans: every continuation decision is read as an evoked decision
               (plan crux omitted; the previous task's winning method)
  plain        Hawkes + hidden Markov-jump level + daily profile, no bursts and no plans (#393492's `plain`
               control, tasks/task-393492/solution/evidence/control_sem.py mode 0)
  noinherit    plans modelled exactly, but each continuation decision scored as an endogenous trade evoked by the
               previous decision of its plan (no cause inheritance along the plan)        [control_sem.py]
  nolevel      the reference with NO activity level (level fixed at 1, daily profile only): level crux omitted
  hourblocks   the reference with the level replaced by free levels per clock hour (fixed effects)
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tasks" / "task-394683" / "solution"))
sys.path.insert(0, str(HERE.parent))               # shipped copy: solution/estimate.py
sys.path.insert(0, str(HERE))
D = 3


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def emit(A, f):
    A = np.where(np.asarray(A) < 1e-4, 0.0, np.asarray(A, float))
    return {"branching_matrix": [[float(x) for x in r] for r in A.round(6)],
            "endogenous_fraction": [float(x) for x in np.clip(np.asarray(f, float), 0, 1).round(6)]}


def v393492(d):
    m = _load("est393492", ROOT / "tasks" / "task-393492" / "solution" / "estimate.py")
    return m.estimate(d)


def plain(d):
    m = _load("sem393492", ROOT / "tasks" / "task-393492" / "solution" / "evidence" / "control_sem.py")
    r = m.fit(d, sweeps=400, bmode=0)
    return emit(r["A"], r["f"])


def noinherit(d):
    import control_sem as C
    r = C.fit(d, 400, mode="noinherit")
    return emit(r["A"], r["f"])


def ref_variant(d, kind):
    import estimate as R
    orig = R.ffbs

    def ffbs_fixed(c, step, isbg, phi, sbin, nsteps, Lq, pri, p, u_jump, u_pick, Lidx):
        Lidx[:, :] = Lq.shape[0] // 2                   # log level 0 everywhere
        return 0.0, 1e-6, 1.0

    R.ffbs = ffbs_fixed
    try:
        if kind == "nolevel":
            out = R.fit(d)
        else:                                           # hourblocks: phi carries per-hour free levels
            rec = pd.read_csv(f"{d}/record.csv")
            span = float(rec["end"].iloc[0] - rec["start"].iloc[0])
            k0, day = R.K, R.DAY
            R.K = int(round(span / 3600.0))             # one profile bin per clock hour of the record
            R.DAY = span                                # hour of record instead of hour of day
            try:
                out = R.fit(d)
            finally:
                R.K, R.DAY = k0, day
    finally:
        R.ffbs = orig
    return emit(out["A"], out["f"])


def main():
    a = sys.argv[1:]
    variant = a[a.index("--variant") + 1]
    d = a[a.index("--data-dir") + 1]; o = a[a.index("--output") + 1]
    if variant == "v393492":
        res = v393492(d)
    elif variant == "plain":
        res = plain(d)
    elif variant == "noinherit":
        res = noinherit(d)
    else:
        res = ref_variant(d, variant)
    json.dump(res, open(o, "w"), indent=1)


if __name__ == "__main__":
    main()
