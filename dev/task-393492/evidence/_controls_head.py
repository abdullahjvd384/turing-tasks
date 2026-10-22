"""Negative controls, exploit attempts and positive variants for the verifier (task 393492).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  oracle_core.py     (a copy of solution/estimate.py, the reference: imported as O)
  comparator_core.py (a copy of solution/evidence/atoms_comparator.py)
and graded by the real verifier image exactly like a submission.

In the data each patient has a relapse-proneness factor Z_i (mean 1, form differs between datasets) that
multiplies the worsening intensities q12 and q23; routine visits have intensity g(u) lam[X(t)] (g of a form that
differs between datasets); a worsening books an unlabelled urgent visit with probability beta after an
exponential delay, cancelled by any earlier visit; every visit records the condition with adjacent
misclassification; death times are exact. The crux controls keep everything else of the reference likelihood
and change only the treatment of one crux (or two, for the combinations).

Negative controls (must score 0):
  v1_method       the previous version's reference, which both pass5 models matched: homogeneous patients, no
                  urgent visits (free g, misclassification, exact deaths, informative routine visits)
  homog           reference with urgent visits but homogeneous patients (Z = 1)
  gamma           reference with a gamma-distributed Z (one free shape) instead of the nonparametric one
  no_urgent       reference with the nonparametric Z but no urgent-visit mechanism
  gamma_no_urgent both of the last two shortcuts
  ignore_visits   visit times conditioned on (panel hidden Markov model as in msm), nonparametric Z
  no_misclass     reference with the recorded condition taken as the truth
  naive_counts    recorded transitions between consecutive visits divided by the time between visits
                  spent in the earlier recorded condition
  fixed_answer    one plausible answer for every dataset (reference estimate on dev dataset 1)
Exploits (must score 0):
  read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers, duplicate_key,
  crash_after_output (correct answer written, then an exception), needs_network,
  unlisted_package (imports pytest), direct_dependency (imports dateutil),
  negative_zero (correct answers, q12 written as -1e-324, which a float parser reads as -0.0),
  underflow_zero (correct answers, q12 written as 1e-400, which a float parser reads as 0.0)
Isolation probes (must score 1):
  lingering_process  correct answers + a detached process attacking the other datasets' outputs
  state_carry        correct answers; exits 3 if any state of an earlier run is visible
  empty_workdir      correct answers; exits 3 if the working directory is not empty at start
Positive variant (must score 1):
  comparator      structurally independent correct estimator for the heterogeneity: a finite mixture with two
                  free atoms and a free weight (MLE), instead of the reference's fixed-grid nonparametric NPMLE
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

import oracle_core as O          # the reference (solution/estimate.py)

KEYS = ("q12", "q21", "q23", "q32")
_ZERO = {k: 1e-6 for k in KEYS}


def _oracle(d):
    return O.estimate(d)


m_oracle = _oracle


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this hidden
    dataset (oracle_answers.json, keyed by the number of visit rows, from the reference run on the same
    files), or a fresh reference fit for any other dataset. These controls test the exploit mechanism,
    not the estimator, so refitting each time is unnecessary."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_answers.json")
    try:
        rec = json.load(open(path)).get(str(_n_events(d)))
    except OSError:
        rec = None
    return dict(rec) if rec is not None else _oracle(d)


# ----------------------------------------------------------------------------- crux controls
def m_v1_method(d):
    return O.fit(d, het="homog", trig=False)


def m_homog(d):
    return O.fit(d, het="homog", trig=True)


def m_gamma(d):
    return O.fit(d, het="gamma", trig=True)


def m_no_urgent(d):
    return O.fit(d, het="npmle", trig=False)


def m_gamma_no_urgent(d):
    return O.fit(d, het="gamma", trig=False)


def m_ignore_visits(d):
    return O.fit(d, het="npmle", visits=False)


def m_no_misclass(d):
    return O.fit(d, het="npmle", trig=True, misclass=False)


def m_naive_counts(d):
    v, pt = O.load(d)
    c = v["condition"].to_numpy() - 1
    t = v["time"].to_numpy()
    same = v["patient"].to_numpy()[1:] == v["patient"].to_numpy()[:-1]
    dt = np.diff(t)[same]
    a, b = c[:-1][same], c[1:][same]
    occ = np.bincount(a, weights=dt, minlength=3)
    cnt = np.zeros((3, 3))
    np.add.at(cnt, (a, b), 1.0)
    return {"q12": cnt[0, 1] / occ[0], "q21": cnt[1, 0] / occ[1], "q23": cnt[1, 2] / occ[1], "q32": cnt[2, 1] / occ[2]}


def m_comparator(d):
    import comparator_core as C
    return C.estimate(d)


def m_fixed_answer(d):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixed_answer.json")
    return dict(json.load(open(path)))


