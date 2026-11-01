"""Structurally independent comparator (graded by the real verifier as the control `independent`; README,
Verification).

Two parts differ from the reference (../estimate.py):
  * the activity level of each instrument is a FINITE-STATE Markov-modulated Poisson process: KS = 12 free level
    values and a FREE KS x KS transition matrix per 60-s step, estimated by Baum-Welch from the exogenous primary
    trades of the current labelling (weak Dirichlet prior on every row; probability of leaving a state within
    one step capped at 60 / 1200, the stated persistence bound); the label sweep uses one level path drawn from
    this model's posterior in every sweep (the reference: a keep-or-redraw jump process on a fixed 41-point grid);
  * the reflexivity index is the spectral radius of the next-generation matrix COUNTED from the sampled
    cascades: every endogenous trade adds one to the cell (its instrument, the burst status of its decision) x
    (the instrument of its decision's parent, the burst status of the parent's decision), and each column is
    divided by the exposure of the parent trades of that type (the evocation mass of the kernel left before the
    end of the record). The reference instead assembles the matrix from fitted parameters (B, pi_S, pi_H, the
    mean burst size, the burst instrument matrix) by the multitype identity.
The label sweep (exogenous primary / later trade / evoked primary with cause inheritance and the inherited
burst probability) and the kernel and burst M-steps are imported from the reference. It runs twice as many
sweeps as the reference, from a different seed.

usage: python mmpp_comparator.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402  the reference: pairs, kernel, label sweep

KS = 12
LEAVE_MAX = 60.0 / 1200.0     # one 60-s step (R.DT) of the stated correlation bound


@njit(cache=False)
