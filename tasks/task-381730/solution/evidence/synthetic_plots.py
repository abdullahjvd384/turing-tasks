"""Text plots of the synthetic data of task 381730 (hawkes-branching-inference) and the reference's estimates against
the truth. Output: synthetic_plots.txt (the upload holds no images).

  1. intraday shape: events per 30-minute bin of the session, pooled over the 20 sessions (development data)
  2. persistence of the activity level: autocorrelation of 5-minute event counts within a session after dividing by
     the pooled intraday shape (development data)
  3. pair-lag density of same-session event pairs relative to a homogeneous process of the same rate (the excess
     below 600 s carries the reaction kernel)
  4. the reference (solution/estimate.py) against the truth: development data (dev_truth.json, never shipped) and the
     six hidden files (tests/data/ground_truth.json; the reference's answers from oracle_answers.json)

usage: python synthetic_plots.py [dev_truth.json]   (default: dev/task-381730/provenance/dev_truth.json of this repo)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV_TRUTH = Path(sys.argv[1]) if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-381730" / "provenance" / "dev_truth.json"
DEV = [TASK / "environment" / "data" / f"dataset_{k}" for k in (1, 2, 3)]
BARS = " .:-=+*#%@"
OUT = []


def say(s=""):
    OUT.append(s)


def load(d, prefix=""):
    ev = pd.read_csv(d / f"{prefix}events.csv")
    ses = pd.read_csv(d / f"{prefix}sessions.csv")
    return ev["time"].to_numpy(float), ev["instrument"].to_numpy(int), ses["open"].to_numpy(float), ses["close"].to_numpy(float)


def spark(v):
    v = np.asarray(v, float)
    lo, hi = v.min(), v.max()
    idx = np.zeros(len(v), int) if hi <= lo else np.round((v - lo) / (hi - lo) * (len(BARS) - 1)).astype(int)
    return "".join(BARS[i] for i in idx)


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, float)))))


# 1 ----------------------------------------------------------------------------------------------------------------
say("1. Events per 30-minute bin of the session (09:30-16:00), pooled over the 20 sessions, by instrument")
for d in DEV:
    t, c, op, cl = load(d)
    s = np.searchsorted(op, t, side="right") - 1
    tau = t - op[s]
    for i in range(3):
        h = np.histogram(tau[c == i], bins=13, range=(0, 23400))[0]
        say(f"   {d.name} i={i} |{spark(h)}| {h.min()}..{h.max()} (max/min {h.max() / max(h.min(), 1):.1f})")
say("   U-shaped and the same in every session (stated); the stated log-slope bound |ln s(t) - ln s(t')| <= |t - t'|/3600")
say("   allows at most a factor e (2.72) per hour; the generator's steepest hour is 2.45 (dataset depth 9).")
say()

# 2 ----------------------------------------------------------------------------------------------------------------
say("2. Autocorrelation of 5-minute counts within a session, after dividing by the pooled intraday shape")
say("   lag (min)        " + "".join(f"{k * 5:>7d}" for k in range(1, 13)))
for d in DEV:
    t, c, op, cl = load(d)
    s = np.searchsorted(op, t, side="right") - 1
    tau = t - op[s]
    for i in range(3):
        m = c == i
        cnt = np.zeros((len(op), 78))
        np.add.at(cnt, (s[m], np.minimum((tau[m] // 300).astype(int), 77)), 1.0)
        shape = cnt.mean(0)
        z = cnt / np.maximum(shape, 1e-9) - 1.0
        ac = []
        for k in range(1, 13):
            a, b = z[:, :-k].ravel(), z[:, k:].ravel()
            ac.append(float(np.corrcoef(a, b)[0, 1]))
        say(f"   {d.name} i={i}     " + "".join(f"{x:7.2f}" for x in ac))
say("   Counts stay clearly correlated at 10-20 minutes, beyond the 600-s kernel support, where only multi-generation")
say("   cascades and the activity level contribute, and decorrelate by 25-30 minutes. A background with independent")
say("   levels per fixed block (blocks_re15, blocks_re5) has no level correlation across block boundaries and")
say("   attributes this clustering to excitation. (Counts carry Poisson noise, so their autocorrelation lies below")
say("   the level's.)")
say()

# 3 ----------------------------------------------------------------------------------------------------------------
edges = np.array([0, 0.01, 0.1, 1, 2, 5, 10, 20, 40, 60, 120, 300, 600, 1200])
say("3. Pair-lag density of same-session event pairs / density of a homogeneous process of the same rate")
say("   lag bin (s)      dataset_1  dataset_2  dataset_3")
cols = []
for d in DEV:
    t, c, op, cl = load(d)
    s = np.searchsorted(op, t, side="right") - 1
    counts = np.zeros(len(edges) - 1)
    for k in range(len(t)):
        j = np.searchsorted(t, t[k] + edges[-1], side="right")
        lag = t[k + 1:j][s[k + 1:j] == s[k]] - t[k]
        counts += np.histogram(lag, bins=edges)[0]
    rate = len(t) / np.sum(cl - op)
    cols.append(counts / (len(t) * rate * np.diff(edges)))
for b in range(len(edges) - 1):
    v = [col[b] for col in cols]
    say(f"   {edges[b]:>6g} - {edges[b + 1]:<6g} " + "".join(f"{x:11.1f}" for x in v) + "  " + "#" * int(min(40, 4 * np.log1p(np.mean(v)) * 3)))
say("   The excess falls steadily over 0-600 s (the kernel support) and stays above 1 beyond it (1.2-1.3 at 10-20")
say("   minutes), where multi-generation cascades and the persistent level both contribute: a model must separate")
say("   the level's share of the clustering from the reactions'.")
say()

# 4 ----------------------------------------------------------------------------------------------------------------
say("4. The reference (solution/estimate.py) against the truth")
say("   dataset      max|dA|   rho est / true    max|df|   f est                      f true")


def row(name, est, tru):
    A, At = np.asarray(est["branching_matrix"]), np.asarray(tru["branching_matrix"])
    f, ft = np.asarray(est["endogenous_fraction"]), np.asarray(tru["endogenous_fraction"])
    say(f"   {name:11s} {np.abs(A - At).max():8.3f}   {rho(A):.3f} / {rho(At):.3f}  {np.abs(f - ft).max():8.3f}   "
        f"{np.round(f, 3).tolist()!s:26s} {np.round(ft, 3).tolist()}")


dev_truth = json.loads(DEV_TRUTH.read_text()) if DEV_TRUTH.exists() else {}
fits = TASK.parents[1] / "dev" / "task-381730" / "v110" / "fits" / "ref"
for d in DEV:
    p = fits / f"dev_{d.name[-1]}.json"
    if d.name in dev_truth and p.exists():
        row(d.name, json.loads(p.read_text()), dev_truth[d.name])
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
answers = json.loads((HERE / "oracle_answers.json").read_text()) if (HERE / "oracle_answers.json").exists() else {}
for h in sorted(truth):
    sha = hashlib.sha256((TASK / "tests" / "data" / h / "hidden_events.csv").read_bytes()).hexdigest()
    if sha in answers:
        row(h, answers[sha], truth[h])
say("   Tolerances: 0.120 (each A entry), 0.055 (spectral radius), 0.095 (each endogenous fraction).")

(HERE / "synthetic_plots.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8", newline="\n")
print("\n".join(OUT))
