"""Science negative controls for trade-burst-reflexivity (estimates computed here once, graded later in the
verifier image by replay).

usage: python science_controls.py --data-dir DIR --output FILE.json --variant NAME
variants
  plain        Hawkes + hidden Markov-jump level + daily profile, no bursts: every fast pair is an evocation
               (burst crux omitted)                                             [control_sem.py, mode 0]
  v393534      the #393534 reference: bursts only after EXOGENOUS primary trades, their trades exogenous; fast
               trades after evoked trades are evocations                       [control_sem.py, mode 1]
  meanfield    bursts after every primary trade with cause inheritance, but a Poisson count law (mean field)
                                                                               [control_sem.py, mode 3]
  noinherit    bursts after every primary trade, exact count law, but burst trades scored as exogenous (no
               cause inheritance)                                              [control_sem.py, mode 5]
  aggregate2   aggregation (Filimonov and Sornette 2015): trades within 2 s of a group's first trade merged
               into one decision; plain Hawkes + level on the decisions; A = (I + M) B with M the mean number of
               later trades per decision; fractions from the decisions' endogenous shares
  nolevel      the reference's exact burst treatment with NO activity level (level fixed at 1, daily profile
               only): level crux omitted
  hourblocks   the reference with the level replaced by free levels per clock hour (fixed effects)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tasks" / "task-393492" / "solution"))
sys.path.insert(0, str(HERE.parent))               # shipped copy: solution/estimate.py
sys.path.insert(0, str(HERE))
D = 3
W = 2.0


def emit(A, f):
    A = np.where(np.asarray(A) < 1e-4, 0.0, np.asarray(A, float))
    return {"branching_matrix": [[float(x) for x in r] for r in A.round(6)],
            "endogenous_fraction": [float(x) for x in np.clip(np.asarray(f, float), 0, 1).round(6)]}


def sem_fit(d, variant):
    import control_sem as C
    r = C.fit(d, sweeps=400, bmode=C.MODES[variant])
    return emit(r["A"], r["f"])


def aggregate_fit(d):
    import control_sem as C
    ev = pd.read_csv(f"{d}/trades.csv")
    t = ev["time"].to_numpy(float); c = ev["instrument"].to_numpy(np.int64)
    lead = np.zeros(len(t), bool); grp = np.zeros(len(t), np.int64)
    g0 = -1; tl = -1e18
    for k in range(len(t)):
        if t[k] - tl > W:
            g0 = k; tl = t[k]; lead[k] = True
        grp[k] = g0
    tmp = Path(tempfile.mkdtemp(prefix="agg_"))
    ev[lead].to_csv(tmp / "trades.csv", index=False)
    (tmp / "record.csv").write_text(Path(f"{d}/record.csv").read_text())
    r = C.fit(str(tmp), sweeps=400, bmode=0)
    Bh = np.asarray(r["A"]); fl = np.asarray(r["f"])            # decision-level matrix and endogenous shares
    nlead = np.bincount(c[lead], minlength=D).astype(float)
    Mh = np.zeros((D, D))                                        # later trades of instrument i per decision on k
    later = ~lead
    np.add.at(Mh, (c[later], c[grp[later]]), 1.0)
    Mh /= np.maximum(nlead[None, :], 1.0)
    A = (np.eye(D) + Mh) @ Bh
    n = np.bincount(c, minlength=D).astype(float)
    comp = np.zeros((D, D))                                      # trades of instrument i in decisions led by k
    np.add.at(comp, (c, c[grp]), 1.0)
    f = (comp @ fl) / n
    return emit(A, f)


def ref_variant(d, kind):
    import estimate as R
    orig = R.ffbs

    def ffbs_fixed(c, step, isbg, binidx, phi, sbin, nsteps, Lq, pri, p, u_init, u_jump, u_pick, Lidx):
        Lidx[:, :] = Lq.shape[0] // 2                   # log level 0 everywhere
        return 0.0, 1e-6, 1.0

    R.ffbs = ffbs_fixed
    if kind == "nolevel":
        out = R.fit(d)
    else:                                               # hourblocks: phi carries per-hour free levels
        rec = pd.read_csv(f"{d}/record.csv")
        span = float(rec["end"].iloc[0] - rec["start"].iloc[0])
        R.K = int(round(span / 3600.0))                 # one profile bin per clock hour of the record
        day = R.DAY
        R.DAY = span                                    # hour of record instead of hour of day
        try:
            out = R.fit(d)
        finally:
            R.DAY = day
    R.ffbs = orig
    return emit(out["A"], out["f"])


def main():
    a = sys.argv[1:]
    variant = a[a.index("--variant") + 1]
    d = a[a.index("--data-dir") + 1]; o = a[a.index("--output") + 1]
    if variant in ("plain", "v393534", "meanfield", "noinherit"):
        res = sem_fit(d, variant)
    elif variant == "aggregate2":
        res = aggregate_fit(d)
    else:
        res = ref_variant(d, variant)
    json.dump(res, open(o, "w"), indent=1)


if __name__ == "__main__":
    main()
