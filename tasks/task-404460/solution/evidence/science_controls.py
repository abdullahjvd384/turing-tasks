"""Science negative controls for hot-potato-reflexivity (estimates computed here once, graded later in the
verifier image by replay).

usage: python science_controls.py --data-dir DIR --output FILE.json --variant NAME
variants (output: decision_matrix, reflexivity_index, endogenous_fraction)
  shared       the reference's exact model with ONE burst probability for every decision (burst propensity not
               inherited); reflexivity from the next-generation matrix with pi_S = pi_H     [../estimate.py]
  plain        Hawkes + hidden Markov-jump level + daily profile, no bursts: every fast pair is an evocation; the
               trade matrix is reported as the decision matrix, its spectral radius as R  [control_sem.py, mode 0]
  noinherit    #393492's exact bursts after every primary trade, one burst probability, burst trades scored
               exogenous (no cause inheritance)                                          [control_sem.py, mode 5]
  aggregate2   aggregation (Filimonov and Sornette 2015): trades within 2 s of a group's first trade merged into
               one decision; plain Hawkes + level on the decisions (decision matrix); R = spectral radius of
               (I + M) B with M the mean number of later trades per decision; fractions from the decisions
  nolevel      the reference with NO activity level (level fixed at 1, daily profile only): level crux omitted
  hourblocks   the reference with the level replaced by free levels per clock hour (fixed effects)
  smoother_s3, smoother_s15
               GPT-6's pooled level smoother (smoother_gpt.py, no bursts) at Gaussian widths of 3 and 15 bins of
               120 s (6 and 30 min); trade matrix as decision matrix, its spectral radius as R
The controls v393492 (#393492's reference unchanged, run_v393492.py) and rho_trade (the reference's own fit with
#393492's reflexivity, the spectral radius of the trade-weighted 3 x 3 trade-level matrix; read from the
reference's diagnostics, no extra fit) are produced by their own scripts.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))               # solution/estimate.py
sys.path.insert(0, str(HERE))
D = 3
W = 2.0


def emit(B, R, f):
    B = np.where(np.asarray(B) < 1e-4, 0.0, np.asarray(B, float))
    return {"decision_matrix": [[float(x) for x in r] for r in B.round(6)],
            "reflexivity_index": round(float(R), 6),
            "endogenous_fraction": [float(x) for x in np.clip(np.asarray(f, float), 0, 1).round(6)]}


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))


def sem_fit(d, variant):
    import control_sem as C
    r = C.fit(d, sweeps=400, bmode=C.MODES[variant])
    if variant == "plain":                          # no bursts: decisions are trades
        return emit(r["A"], rho(r["A"]), r["f"])
    # noinherit: #393492's reference structure; its decision-level matrix is not returned, so B is recovered
    # from the trade-level matrix A = (I + M) B with M = p E[n] q^T from its burst law
    pc = np.asarray(r["pcount"]); q = np.asarray(r["q"])
    M = (np.arange(len(pc)) * pc).sum() * q.T
    B = np.linalg.solve(np.eye(D) + M, np.asarray(r["A"]))
    return emit(np.maximum(B, 0.0), rho(r["A"]), r["f"])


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
    return emit(Bh, rho(A), f)


def ref_variant(d, kind):
    import estimate as R
    if kind == "shared":
        out = R.fit(d, heritable=False)
        return emit(out["B"], out["rho"], out["f"])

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
        R.DAY = span                                    # hour of record instead of hour of day
        out = R.fit(d)
    return emit(out["B"], out["rho"], out["f"])


def smoother(d, width):
    with tempfile.TemporaryDirectory() as tmp:
        o = Path(tmp) / "s.json"
        subprocess.run([sys.executable, str(HERE / "smoother_gpt.py"), "--data-dir", d, "--output", str(o),
                        "--smooth", str(width)], check=True)
        r = json.loads(o.read_text())
    return emit(r["branching_matrix"], rho(r["branching_matrix"]), r["endogenous_fraction"])


def main():
    a = sys.argv[1:]
    variant = a[a.index("--variant") + 1]
    d = a[a.index("--data-dir") + 1]; o = a[a.index("--output") + 1]
    if variant in ("plain", "noinherit"):
        res = sem_fit(d, variant)
    elif variant == "aggregate2":
        res = aggregate_fit(d)
    elif variant.startswith("smoother_s"):
        res = smoother(d, float(variant[len("smoother_s"):]))
    else:
        res = ref_variant(d, variant)
    json.dump(res, open(o, "w"), indent=1)


if __name__ == "__main__":
    main()
