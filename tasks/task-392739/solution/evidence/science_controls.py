"""Science controls (task 392739): estimators that each omit one part of the problem, run with the same command line as
a submission. Their outputs are computed once outside the verifier (run_method.py) and replayed by controls.py.

usage: python science_controls.py <method> --data-dir DIR --output FILE.json
  naive_hawkes          standard three-type Hawkes EM on the detected cases (known serial interval, constant
                        importation), import flags ignored: reads tracing clusters as transmission
  rescaled_naive        naive_hawkes's matrix divided by the overall detection share implied by pi_symptom and
                        pi_trace: the usual "correct for under-ascertainment" step
  detected_parents      flagged importations as the only background, every other detected case attributed to an
                        earlier DETECTED case: undetected infections and tracing ignored
  tracing_ignored       the reference (../estimate.py) with detection independent of the genealogy (every infection
                        detected with the same probability, matched to the observed share)
  smoother_<w>d         generic nonparametric baseline: naive_hawkes with a Gaussian-smoothed time-varying importation
                        level (bandwidth w = 7, 15, 20, 30 or 45 days)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE_VARIANTS = ("tracing_ignored",)


def main():
    method, rest = sys.argv[1], sys.argv[2:]
    if method in REFERENCE_VARIANTS:
        cmd = [sys.executable, os.path.join(HERE, "..", "estimate.py"), "--variant", method] + rest
        sys.exit(subprocess.run(cmd).returncode)
    import argparse
    from naive_methods import METHODS                    # standard EM shortcuts (naive_methods.py)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(rest)
    rho = float(METHODS[method](args.data_dir))
    with open(args.output, "w") as fh:
        json.dump({"reproduction_number": rho}, fh)


if __name__ == "__main__":
    main()
