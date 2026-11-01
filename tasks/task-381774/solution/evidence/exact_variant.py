"""Correct alternative without the reference's approximations (graded by the real verifier as the control
`exact_variant`; README, Verification). The reference's model and algorithm (as implemented in
control_sem.py: Markov-jump level, exact co-evoked clusters, latent unrecorded calls moved by independence
Metropolis-Hastings), with
  * no cap on the size of a co-evoked cluster (reference: at most 10 followers; NMAX = 40 here, above every
    generated cluster),
  * the co-evoked window widened by 1.5 ms to 2.0015 s, so that a follower whose delay is just under 2 s is
    still eligible after both times were rounded to the millisecond,
  * a 30-s level step (reference: 60 s) and a 61-point log grid (reference: 41),
  * the exact weight and time draw for opening an unrecorded call near the end of the record (reference:
    the end-of-record factor at the recorded call's time),
  * the full augmented-likelihood M-step for the unrecorded species with the end-of-record censoring of its
    children (reference: zero-truncated Poisson step without censoring),
  * a different random seed and 500 sweeps (reference: 400).
The time moves and the split / merge moves of the unrecorded calls are the reference's (estimate.move_events,
estimate.block_moves).

usage: python exact_variant.py DATA_DIR OUT.json      (or --data-dir DIR --output FILE.json)
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import control_sem as E  # noqa: E402


def fit(data_dir):
    return E.fit(data_dir, level="mjp", unrec="latent", cm="exact", events="mh", umstep="full", exact_end=True,
                 sweeps=500, seed=7, nmax=40, Wc=2.0015, DT=30.0, Q=61)


def estimate(data_dir):
    est = E.emit(fit(data_dir))
    return {"response_matrix": est["response_matrix"], "response_fraction": est["response_fraction"]}


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--data-dir" in a:
        d = a[a.index("--data-dir") + 1]; o = a[a.index("--output") + 1]
        with open(o, "w") as fh:
            json.dump(estimate(d), fh, indent=1)
    else:
        t0 = time.time()
        E.finish(fit(a[0]), a[0], a[1], t0)
