"""Structurally independent comparator for the tolerance rationale (graded by the real verifier as the control
`independent`; README, Verification). Built on control_sem.py, a separate implementation of the model, and
different from the reference (../estimate.py) in three ingredients:

  * activity level: a FINITE-STATE Markov-modulated Poisson process per species, K = 12 free level values and
    a FREE 12 x 12 transition matrix per 60-s step (Baum-Welch with a weak Dirichlet prior, the stated
    persistence bound imposed: leaving a state within one step has probability at most 60 / 1200), one path
    drawn from its posterior per sweep (reference: fixed 41-point log grid, keep-or-redraw transition);
  * unrecorded-call times: griddy Gibbs on 200 randomly shifted quantile points of the first child's kernel,
    weighted by the other children and the end-of-record factor (reference: independence Metropolis-Hastings);
  * unrecorded-species parameters: numerical maximisation of the full augmented likelihood over (B, c_u,
    gamma_u) with mu_u profiled and the end-of-record censoring of the children (reference: closed-form
    zero-truncated Poisson step and a separate kernel step);
plus exact weights for opening an unrecorded call near the end of the record, a different seed and twice the
reference's sweeps. The split / merge moves between an exogenous call with responses and an unrecorded call
with children are the reference's (estimate.block_moves): without such a block move a single-site sampler mixes
too slowly on large sibling groups.

usage: python mmpp_comparator.py DATA_DIR OUT.json      (or --data-dir DIR --output FILE.json)
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import control_sem as E  # noqa: E402


def fit(data_dir, sweeps=800, seed=1):
    return E.fit(data_dir, level="mmpp", unrec="latent", cm="exact", events="grid", umstep="full",
                 exact_end=True, sweeps=sweeps, seed=seed)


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
