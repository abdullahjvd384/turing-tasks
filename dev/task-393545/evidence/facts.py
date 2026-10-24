"""Measured facts behind every bound stated in instruction.md, for every generated dataset (task 393545).

usage: python facts.py > facts.txt
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tasks", "task-393545", "tests"))
from generate_data import SPECS, alpha_law, simulate, truth, w_form  # noqa: E402


def min_stay(lv, P):
    """Smallest probability, over states, that W keeps its value in the next month."""
    same = np.isclose(lv[:, None], lv[None, :])
    return float((P * same).sum(1).min())


def lag1(lv, P, pi):
    v = pi @ lv ** 2
    return float((pi * lv) @ P @ lv / v)


print("dataset    N     months alpha support    W form       |W|max  W mean    W sd  min stay  lag-1 corr  beta  px    "
      "gamma  delta     employed outreach e0     e1     verified misreported")
dev_max = 0
for name, p in SPECS.items():
    ax, aw = alpha_law(p); lv, P, pi = w_form(p["W"])
    R, V, X, S = simulate(p)
    supp = ax[aw > 0]
    tr = truth(p)
    if name.startswith("dataset_"):
        dev_max = max(dev_max, p["N"])
    print(f"{name:10s} {p['N']:5d} {S.shape[1]:6d} [{supp.min():+.2f}, {supp.max():+.2f}]  {p['W']:12s} {abs(lv).max():.2f}   "
          f"{pi @ lv:+.1e} {np.sqrt(pi @ lv ** 2):.2f}  {min_stay(lv, P):.3f}     {lag1(lv, P, pi):.3f}       "
          f"{p['beta']:.2f}  {p['px']:.2f}  {tr['gamma']:.2f}   {tr['delta']:.4f}    {S.mean():.3f}    {X.mean():.3f}    {p['e0']:.3f}  {p['e1']:.3f}  "
          f"{(V >= 0).mean():.3f}    {(R != S).mean():.4f}")
hid = [p["N"] for n, p in SPECS.items() if n.startswith("hidden_")]
print(f"\nhidden persons {min(hid)}-{max(hid)}; largest development dataset {dev_max}; ratio {max(hid) / dev_max:.4f}")
print("instruction bounds: alpha in [-6, 6]; |W| <= 3; W keeps its value in every month with probability >= 0.92; e0, e1 <= 0.05")
