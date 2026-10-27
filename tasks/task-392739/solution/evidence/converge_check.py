"""Convergence ledger: the reference objective (negative log-likelihood of marker series and exits plus the Poisson
term of the cohort size) evaluated at the GENERATING parameters of each hidden dataset, against the objective the
shipped reference reached (fitted_objectives.json, the nll printed by solution/estimate.py in the runs recorded in
fits.jsonl). A fit at or below the truth's value is converged. Writes convergence.txt.
usage (from the task folder, root-only data): python3 solution/evidence/converge_check.py"""
import json
import os
import shutil
import sys
import tempfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(TASK, "solution"))
sys.path.insert(0, os.path.join(TASK, "tests"))
import estimate as R       # noqa: E402
import generate_data as G  # noqa: E402

fitted = json.load(open(os.path.join(HERE, "fitted_objectives.json")))
lines = ["Convergence ledger of the shipped reference (solution/estimate.py) on every hidden dataset: the fitted objective",
         "(negative log-likelihood of the marker series and exits plus the Poisson term of the cohort size) against the same",
         "objective evaluated at the generating parameters; a fit at or below the truth's value is converged."]
for name, seed, alpha, Q, h, d, mu, sigma, W, delta, n in G.SPECS:
    if not name.startswith("hidden"):
        continue
    tmp = tempfile.mkdtemp()
    for f in ("followup.csv", "marker.csv", "design.json"):
        shutil.copyfile(os.path.join(TASK, "tests", "data", name, "hidden_" + f), os.path.join(tmp, f))
    D, levels = R.load(tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    K = len(h)
    th = R.pack(alpha, Q, h, d, mu, sigma)
    at_truth = R.Likelihood(D, K).negloglik(th)
    fit = fitted[name]
    lines.append(f"{name}: objective at truth {at_truth:.2f}; fitted {fit:.2f}; fitted - truth = {fit - at_truth:+.2f}")
    print(lines[-1], flush=True)
open(os.path.join(HERE, "convergence.txt"), "w", newline="\n").write("\n".join(lines) + "\n")
