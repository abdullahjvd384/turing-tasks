"""Science negative controls for task 381774 (estimates computed here once, graded later in the verifier image
by replay). Each omits exactly one crux and keeps the correct treatment of the others.

usage: python science_controls.py DATA_DIR OUT.json --method NAME
methods
  plain393534      #393534's reference unchanged (../estimate.py with use_u=False): co-evoked clusters and the
                   activity level exact, NO unrecorded species (new crux omitted)
  unrec_meanfield  unrecorded species at first order only: a constant extra rate kappa_i of calls evoked by
                   the unrecorded species, additive to the exogenous rate, counted as evoked (its average
                   effect is right; the sibling clustering of its children is ignored)
  unrec_level      unrecorded species absorbed into a shared fast level (common factor across species, free
                   switching per 60-s step) on top of the per-species level; its children count as exogenous
  nolevel          everything exact, no activity level (daily profile only)
  hourblocks       everything exact, a free level per clock hour of the record instead of the latent level
  meanfield        everything exact, co-evoked clusters in mean field (Poisson count law)
  censor2          everything exact, no co-evoked term: lags <= 2 s excluded from the responses, A corrected
                   by the stated kernel's mass beyond 2 s, expected short-lag responses added to the fraction
  smoother_s3      GPT-6's pooled level smoother (smoother_gpt.py), Gaussian width 6 min
  smoother_s15     the same at 30 min
  refcheck         the engine with every crux treated (sanity check against ../estimate.py; not a control)
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import control_sem as E  # noqa: E402

ENGINE = {
    "unrec_meanfield": dict(unrec="meanfield"),
    "unrec_level": dict(unrec="sharedlevel"),
    "nolevel": dict(level="none"),
    "hourblocks": dict(level="hour"),
    "meanfield": dict(cm="poisson"),
    "censor2": dict(cm="censor2"),
    "refcheck": dict(),
}


def fit(data_dir, method):
    if method == "plain393534":
        import estimate as R
        return R.fit(data_dir, use_u=False)
    if method.startswith("smoother_s"):
        import smoother_gpt as S
        S.FIX_SMOOTH = float(method[len("smoother_s"):]); S.FIX_PRIOR = 2.0
        ans, _ = S.run(str(data_dir))
        import numpy as np
        A = np.asarray(ans["response_matrix"])
        return dict(A=A.tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=ans["response_fraction"])
    return E.fit(data_dir, **ENGINE[method])


if __name__ == "__main__":
    a = sys.argv[1:]
    method = a[a.index("--method") + 1]
    t0 = time.time()
    E.finish(fit(a[0], method), a[0], a[1], t0)
