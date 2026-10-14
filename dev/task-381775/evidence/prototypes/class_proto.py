"""Prototype of the structural hardening candidate "size-class heterogeneity of G" (2026-10-14).

Literature with three size classes among all studies run: the standard errors of a class lie on
their own part of [0.1, 0.5]; within a class the true effect is independent of the standard
error; the distribution of true effects differs between classes (small studies find larger
effects: the classical small-study effect); the publication function p(t) is shared.
Target: mean true effect over all studies run = sum_c pi_c mean(G_c), with pi_c the class shares
among ALL studies run (not among the published ones).

Measured here, on fresh simulated literatures:
  pooled    the current reference on (y, s) alone, ignoring the class: the universal per-row
            route, misspecified because theta is no longer independent of s marginally
  pubshare  stratified means (per-class reference fits) weighted by the PUBLISHED class shares
  ht_true   stratified means weighted by Horvitz-Thompson shares sum_i 1/Z_c(s_i) with the TRUE
            (G_c, p): checks the identity pi_c ∝ sum_{i in c} 1/Z_c(s_i) and isolates the
            weighting error from the estimation error
usage: python class_proto.py <rep_from> <rep_to> [out.jsonl]
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import gamma as gamma_dist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1] / "provenance"))
import generate_data as GD  # noqa: E402

spec = importlib.util.spec_from_file_location("oracle_core", ROOT / "tasks/task-381775/solution/estimate.py")
REF = importlib.util.module_from_spec(spec); spec.loader.exec_module(REF)

# class: (share among all studies run, s range (log-uniform here), G)
CLASSES = {
    "large":  (0.20, (0.10, 0.16), ("normal", 0.10, 0.20)),
    "medium": (0.30, (0.15, 0.30), ("normal", 0.22, 0.22)),
    "small":  (0.50, (0.28, 0.50), ("gamma", 2.0, 0.40, 0.28, +1)),
}
P = ("steps", [0.0, 1.96], [0.15, 0.40, 1.0])
K = 12000


def truth():
    return sum(w * GD.g_mean(g) for w, _, g in CLASSES.values())


def simulate(seed):
    rng = np.random.default_rng(seed)
    names = list(CLASSES)
    shares = np.array([CLASSES[n][0] for n in names])
    ys, ss, cs, n_pub = [], [], [], 0
    while n_pub < K:
        n = 4 * K
        c = rng.choice(len(names), size=n, p=shares)
        s = np.empty(n); th = np.empty(n)
        for k, nm in enumerate(names):
            idx = np.flatnonzero(c == k)
            lo, hi = np.log(CLASSES[nm][1][0]), np.log(CLASSES[nm][1][1])
            s[idx] = np.exp(lo + (hi - lo) * rng.random(len(idx)))
            th[idx] = GD.g_draw(CLASSES[nm][2], len(idx), rng)
        y = th + s * rng.standard_normal(n)
        keep = np.flatnonzero(rng.random(n) < GD.p_eval(P, y / s))[:K - n_pub]
        ys.append(y[keep]); ss.append(s[keep]); cs.append(c[keep]); n_pub += len(keep)
    return np.concatenate(ys), np.concatenate(ss), np.concatenate(cs), names


def g_pdf_grid(g):
    """density of G on a theta grid (for the true Z)"""
    if g[0] == "normal":
        th = np.linspace(g[1] - 6 * g[2], g[1] + 6 * g[2], 1201)
        return th, np.exp(-0.5 * ((th - g[1]) / g[2]) ** 2)
    shape, mean, sd, sign = g[1:]
    scale = sd / np.sqrt(shape)
    x = np.linspace(1e-6, shape * scale + 12 * sd, 2401)
    th = mean - shape * scale + x if sign > 0 else mean + shape * scale - x
    return th, gamma_dist.pdf(x, shape, scale=scale)


def z_true(g, s):
    """Z_c(s) = E[p(T) | s] under the true G_c and p (steps), by quadrature over theta"""
    th, w = g_pdf_grid(g); w = w / w.sum()
    cuts = np.array(P[1]); lev = np.array(P[2])
    # P(T in cell k | theta, s) with T ~ N(theta/s, 1)
    mu = th[None, :] / s[:, None]
    F = ndtr(cuts[None, None, :] - mu[:, :, None])              # (n, grid, cuts)
    cell = np.concatenate([F[:, :, :1], np.diff(F, axis=2), 1 - F[:, :, -1:]], axis=2)
    return (cell @ lev) @ w


def run(seed):
    y, s, c, names = simulate(seed)
    row = dict(seed=seed, truth=truth(), K=int(len(y)))
    t0 = time.time()
    row["pooled"] = REF.estimate(y, s)[0]; row["pooled_sec"] = round(time.time() - t0, 1)
    means, pub_share, ht_w = {}, {}, {}
    for k, nm in enumerate(names):
        idx = c == k
        pub_share[nm] = float(idx.mean())
        ht_w[nm] = float(np.sum(1.0 / z_true(CLASSES[nm][2], s[idx])))
        t0 = time.time()
        means[nm] = REF.estimate(y[idx], s[idx])[0]
        row[f"sec_{nm}"] = round(time.time() - t0, 1)
    tot = sum(ht_w.values())
    row["class_means_hat"] = means
    row["class_means_true"] = {nm: GD.g_mean(CLASSES[nm][2]) for nm in names}
    row["pub_share"] = pub_share
    row["ht_share"] = {nm: ht_w[nm] / tot for nm in names}
    row["pubshare"] = float(sum(pub_share[nm] * means[nm] for nm in names))
    row["ht_true"] = float(sum(ht_w[nm] / tot * means[nm] for nm in names))
    row["ht_true_truemeans"] = float(sum(ht_w[nm] / tot * GD.g_mean(CLASSES[nm][2]) for nm in names))
    return row


if __name__ == "__main__":
    r0, r1 = int(sys.argv[1]), int(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "class_proto.jsonl"
    for rep in range(r0, r1):
        row = run(7_700_000 + rep)
        with open(out, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row) + "\n")
        e = lambda k: "%+.3f" % (row[k] - row["truth"])
        print(f"rep {rep} truth {row['truth']:.3f} pooled {e('pooled')} ({row['pooled_sec']}s) "
              f"pubshare {e('pubshare')} ht_true {e('ht_true')} ht_true_truemeans {e('ht_true_truemeans')} "
              f"pub_share {json.dumps({k: round(v, 3) for k, v in row['pub_share'].items()})} "
              f"ht_share {json.dumps({k: round(v, 3) for k, v in row['ht_share'].items()})} "
              f"means_hat {json.dumps({k: round(v, 3) for k, v in row['class_means_hat'].items()})}", flush=True)
