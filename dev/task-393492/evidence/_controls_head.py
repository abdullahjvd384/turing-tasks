"""Negative controls, exploit attempts and positive variants for the verifier (task 393492).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  oracle_core.py     (a copy of solution/estimate.py, the reference: imported as O)
  comparator_core.py (a copy of solution/evidence/discrete_comparator.py)
and graded by the real verifier image exactly like a submission.

In the data the visit intensity after the entry visit is g(u) lam[X(t)] (u = time since the previous
visit, g of a form that differs between datasets), every visit records the condition with adjacent
misclassification, and death times are exact. The crux controls keep everything else of the reference
likelihood and change only the treatment of one crux (or two, for the combinations).

Negative controls (must score 0):
  ignore_visits   continuous-time hidden Markov panel model (misclassification, exact death times) that
                  conditions on the visit times, as msm does: visits treated as non-informative
  msm_plain       the same with the recorded condition taken as the truth (no misclassification)
  const_g         joint visit model with g = 1 (a Markov-modulated Poisson process of visits)
  weibull_g       joint visit model with a parametric Weibull-type g(u) = (u / 30)^(k - 1)
  no_misclass     joint visit model with free g, the recorded condition taken as the truth
  const_g_no_misclass  both of the last shortcuts at once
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
  comparator      structurally independent correct estimator: discrete-time (one-day step) hidden Markov
                  model of the daily visit indicators with a log-spline g, fitted by maximum likelihood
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
def m_ignore_visits(d):
    return O.fit(d, "ignore_visits")


def m_msm_plain(d):
    return O.fit(d, "msm_plain")


def m_const_g(d):
    return O.fit(d, "const_g")


def m_weibull_g(d):
    return O.fit(d, "weibull_g")


def m_no_misclass(d):
    return O.fit(d, "no_misclass")


def m_const_g_no_misclass(d):
    return O.fit(d, "const_g_no_misclass")


def m_naive_counts(d):
    v, pt = O.load(d)
    return O.naive_counts(v)


def m_comparator(d):
    import comparator_core as C
    return C.estimate(d)


def m_fixed_answer(d):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixed_answer.json")
    return dict(json.load(open(path)))


