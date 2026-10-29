"""Science controls (task 392739, v2): estimators that each omit one part of the problem, run with the same command
line as a submission. Their outputs are computed once outside the verifier (run_method.py) and replayed by controls.py.

usage: python science_controls.py <method> --data-dir DIR --output FILE.json
  conditional_intensity     the v1 winning approach (exact first-moment conditional intensity of the thinned six-type
                            process given the observed history, Poisson quasi-likelihood), importations mu V, eta
                            ignored (conditional.py)
  conditional_spline_<w>    the same with a flexible importation factor exp(spline), knots every 7 or 30 days
  naive_hawkes              three-type Hawkes EM on the detected cases, constant importation (naive_methods.py)
  travel_hawkes             the same with importation rate mu V(t)
  smoother_<w>d             travel_hawkes with a Gaussian-smoothed importation factor, w = 3, 7, 15, 30, 60 days
  tracing_ignored           the reference (../estimate.py) with detection independent of the genealogy
  eta_ignored               the reference without the importation-noise term (eta assumed constant)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE_VARIANTS = ("tracing_ignored", "eta_ignored")


def main():
    method, rest = sys.argv[1], sys.argv[2:]
    if method in REFERENCE_VARIANTS:
        cmd = [sys.executable, os.path.join(HERE, "..", "estimate.py"), "--variant", method] + rest
        sys.exit(subprocess.run(cmd).returncode)
    import argparse
    sys.path.insert(0, HERE)
    from naive_methods import METHODS as NAIVE
    from conditional import METHODS as COND
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(rest)
    rho = float({**NAIVE, **COND}[method](args.data_dir))
    with open(args.output, "w") as fh:
        json.dump({"reproduction_number": rho}, fh)


if __name__ == "__main__":
    main()
