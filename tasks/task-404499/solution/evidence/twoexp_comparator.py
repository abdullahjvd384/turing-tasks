"""Correct alternative 1 (comparator with a different level model), run live by the verifier as the control
`twoexp`.

The reference models the activity level by the stated law: a product of a day factor, a shared traffic regime and
a health regime per service (three independent factors with mean 1), whose cross-service autocovariance is the
closed form in Problem.level_factors. This comparator does not use that law. Its level autocovariance is a free
"common plus service-specific" mixture of two exponentials with free time scales,
    K_ij(u) = sum_{k=1,2} (b_k + [i = j] e_k) exp(-|u| / tau_k),   b_k, e_k >= 0, 420 s <= tau_k <= 6.2 h,
a positive-definite class of shared and service-specific regime processes with exponential memories. It does not
contain the stated covariance exactly: the stated covariance has a constant shared part (the session factor), which
this class can only approach with a long time scale (within a session of 6.5 h), and its service-specific part has
two exponentials, with time scales tauU and 1 / (1 / tauU + 1 / tauM) (0.76-0.83 tauU in the generated sets), which
this class merges into one. Everything else
(exact binned moments, profile fit, composite likelihood, exact gradient) is the reference's own code, imported from
../estimate.py: the comparison isolates the model of the level. It is not independent of the reference in the
rest.

usage: python3 twoexp_comparator.py --data-dir <DIR> --output <FILE>
(for a live verifier run it is installed as /root/estimator/estimate.py with the reference next to it as
reference_core.py)
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (HERE, os.path.join(HERE, "..")):
    if os.path.exists(os.path.join(cand, "reference_core.py")) or os.path.exists(os.path.join(cand, "estimate.py")):
        sys.path.insert(0, cand)
try:
    import reference_core as R      # live installation: /root/estimator/reference_core.py
except ImportError:
    import estimate as R            # in the repository: solution/estimate.py
import numpy as np  # noqa: E402

TAU_MIN = R.TAU_MIN


class TwoExpProblem(R.Problem):
    """Level covariance sum_k (b_k + [i = j] e_k) r_k (k = 1, 2), parameters per scale k: log b_k, log e_k,
    log(tau_k - 420)."""
    NSCALE = 2
    LEVEL_BOUNDS = [(-8.0, 2.0), (-8.0, 2.0), (0.0, 10.0)] * NSCALE
    LEVEL_START = ([np.log(0.02), np.log(0.3), np.log(800.0 - TAU_MIN)]
                   + [np.log(0.15), np.log(0.02), np.log(4000.0 - TAU_MIN)])

    def level_factors(self, xl):
        NS = R.NS
        common = np.zeros((NS, NS)); own = np.zeros((NS, NS))
        for k in range(self.NSCALE):
            b, e, tau = np.exp(xl[3 * k]), np.exp(xl[1 + 3 * k]), TAU_MIN + np.exp(xl[2 + 3 * k])
            r = R.level_corr(NS, tau)[R.LAG]
            common += b * r; own += e * r
        return common, own

    def level_summary(self, xl):
        out = {}
        for k in range(self.NSCALE):
            out[f"b{k}"] = float(np.exp(xl[3 * k])); out[f"e{k}"] = float(np.exp(xl[1 + 3 * k]))
            out[f"tau{k}"] = float(TAU_MIN + np.exp(xl[2 + 3 * k]))
        return out


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    counts, mask = R.read_bars(os.path.join(a.data_dir, "bars.csv"))
    out, diag = R.estimate(counts, mask, t0 + R.TIME_GUARD, problem=TwoExpProblem)
    with open(a.output, "w") as fh:
        json.dump(out, fh)
    if os.environ.get("MBC_DEBUG"):
        print(json.dumps(dict(diag, seconds=round(time.time() - t0, 1))), file=sys.stderr)


if __name__ == "__main__":
    main()
