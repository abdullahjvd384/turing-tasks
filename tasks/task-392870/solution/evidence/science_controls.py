"""Negative science controls of news-spike-reflexivity (task 392870): each is the reference (solution/estimate.py,
imported as ref_core) with ONE structure removed or replaced, or a generic baseline. Their estimates of the hidden
files are computed once outside the verifier and graded in the verifier image by replay (controls.py); every one
must score 0.

  nonews      no news layer: bursts with cause inheritance and the stated C x D factor level, exact (every
              exogenous decision is base flow, no after-news reactivity)
  noboost     the news layer kept, but reactions are news-blind (kappa fixed at 0)
  fastlevel   no news layer, but a FAST free level: Markov refresh factors with no persistence cap (refresh
              probability up to 0.5 per 60-s step) on a wider grid, so the level may follow minutes-long spikes
  detect      threshold heuristic: trades in the spike detector's runs (the reference's initialisation) are news,
              frozen; everything else fitted by the reference without a news sampler
  noburst     no legs (every fast follower is an evocation or exogenous)
  noinherit   legs always base exogenous (no cause inheritance)
  nolevel     no activity level (daily profile only), news layer kept
  smoother_s3 / smoother_s15  GPT-6's pooled level smoother (smoother_gpt.py) at two widths; no news layer
usage: python3 science_controls.py METHOD DATA_DIR OUT_JSON
"""
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_core as rc  # noqa: E402

METHODS = ("nonews", "noboost", "fastlevel", "detect", "noburst", "noinherit", "nolevel", "smoother_s3",
           "smoother_s15")


class FastRefresh(rc.Refresh):
    """Markov refresh factor on a 49-point grid over +-4 in log, refresh probability free up to 0.5 per step."""

    def __init__(self, rows, nst):
        super().__init__(rows, nst)
        self.grid = rc.np.exp(rc.np.linspace(-4.0, 4.0, 49)); self.idx[:] = 24

    def sample(self, cnt, E, rng):
        keep = rc.PJ_MAX
        rc.PJ_MAX = 0.5
        try:
            return super().sample(cnt, E, rng)
        finally:
            rc.PJ_MAX = keep


class FastLevel(rc.FactorLevel):
    component = FastRefresh


def run(method, data_dir):
    if method.startswith("smoother_"):
        import smoother_gpt as S
        S.FIX_SMOOTH = {"smoother_s3": 3.0, "smoother_s15": 15.0}[method]
        S.FIX_PRIOR = 2.0
        ans, _ = S.run(data_dir)
        return {"branching_matrix": ans["branching_matrix"], "endogenous_fraction": ans["endogenous_fraction"],
                "news_fraction": [0.0, 0.0, 0.0]}, {}
    kw = {"nonews": dict(news=False), "noboost": dict(boost=False),
          "fastlevel": dict(news=False, level_model=FastLevel),
          "detect": dict(detect=True), "noburst": dict(bursts=False), "noinherit": dict(inherit=False),
          "nolevel": dict(level=False)}[method]
    est, diag = rc.fit(data_dir, **kw)
    return rc.answer(est), diag


if __name__ == "__main__":
    m, d, o = sys.argv[1:4]
    ans, _ = run(m, d)
    with open(o, "w") as fh:
        json.dump(ans, fh, indent=1)
