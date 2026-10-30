"""Science negative controls (estimates computed here once, graded later in the verifier image by replay).

usage: python science_controls.py --data-dir DIR --output FILE.json --variant NAME
variants
  plain          #381730's method on a continuous record: Hawkes + hidden Markov-jump level + daily profile,
                 no common-mode term (common-mode crux omitted)            [proto em.py mode plain]
  censor2        plain, but lags <= 2 s are not allowed as propagation; A corrected by the stated kernel's
                 mass beyond 2 s; f from A                                     [em.py mode censor]
  meanfield      plain + common-mode followers in mean field (Poisson count, any background trip)
                                                                               [em.py mode cm]
  nolevel        the reference's exact common-mode treatment with NO weather level (level fixed at 1,
                 daily profile only): level crux omitted
  hourblocks     the reference with the level replaced by free levels per clock hour (fixed effects):
                 the textbook block model
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tasks" / "task-393534" / "solution"))
sys.path.insert(0, str(HERE.parent))               # shipped copy: solution/estimate.py
sys.path.insert(0, str(HERE.parent / "proto"))
sys.path.insert(0, str(HERE))                     # shipped copy: control_em.py next to this file


def emit(A, f):
    A = np.where(np.asarray(A) < 1e-4, 0.0, np.asarray(A, float))
    return {"propagation_matrix": [[float(x) for x in r] for r in A.round(6)],
            "propagated_fraction": [float(x) for x in np.clip(np.asarray(f, float), 0, 1).round(6)]}


def proto_fit(d, mode, W=2.0):
    try:
        import em
    except ImportError:
        import control_em as em
    import pandas as pd
    ev = pd.read_csv(f"{d}/trips.csv")
    tmp = Path(os.environ.get("TMPDIR", "/tmp" if os.name != "nt" else os.environ["TEMP"])) / f"ctl_{os.getpid()}"
    tmp.mkdir(exist_ok=True)
    ev.to_csv(tmp / "events.csv", index=False)          # em.py reads events.csv (time, region), record from day 0
    r = em.fit(str(tmp), mode, W)
    return emit(r["A"], r["f"])


def ref_variant(d, kind):
    import estimate as R
    orig = R.ffbs

    def ffbs_fixed(c, step, isbg, binidx, phi, sbin, nsteps, Lq, pri, p, u_init, u_jump, u_pick, Lidx):
        Lidx[:, :] = Lq.shape[0] // 2                   # log level 0 everywhere
        return 0.0, 1e-6, 1.0

    if kind == "nolevel":
        R.ffbs = ffbs_fixed
        out = R.fit(d)
    else:                                               # hourblocks: phi carries per-hour free levels
        import pandas as pd
        R.ffbs = ffbs_fixed
        rec = pd.read_csv(f"{d}/record.csv")
        span = float(rec["end"].iloc[0] - rec["start"].iloc[0])
        R.K = int(round(span / 3600.0))                 # one profile bin per clock hour of the record
        old_fit = R.fit

        def fit_blocks(data_dir, sweeps=400, seed=0, burn=None):
            day = R.DAY
            R.DAY = span                                # hour of record instead of hour of day
            try:
                return old_fit(data_dir, sweeps, seed, burn)
            finally:
                R.DAY = day
        out = fit_blocks(d)
    R.ffbs = orig
    return emit(out["A"], out["f"])


def main():
    a = sys.argv[1:]
    variant = a[a.index("--variant") + 1]
    d = a[a.index("--data-dir") + 1]; o = a[a.index("--output") + 1]
    if variant in ("plain", "meanfield"):
        res = proto_fit(d, "plain" if variant == "plain" else "cm")
    elif variant == "censor2":
        res = proto_fit(d, "censor", 2.0)
    else:
        res = ref_variant(d, variant)
    json.dump(res, open(o, "w"), indent=1)


if __name__ == "__main__":
    main()
