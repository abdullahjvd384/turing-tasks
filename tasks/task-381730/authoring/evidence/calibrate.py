"""Tolerance calibration by Monte Carlo.

For every parameter set in generate_data.SPECS, re-simulate R independent replicates (fresh
seeds, same parameters) and record, for each estimator, the errors against the realised truth:
  max_ij |A_hat - A|, |rho(A_hat) - rho(A)|, max_i |f_hat_i - f_i|

Estimators:
  oracle        solution/estimate.py (sum-of-exponentials kernel, shared time-of-day bins, AIC
                over K, recorded windows)
  exp_kernel    the same pipeline with a single-exponential kernel (exp_kernel_estimator.py)
  const         oracle kernel, constant background per instrument
  per_session   oracle kernel, separate 13-bin background for every session (over-flexible)
  gaps_ignored  oracle model, outages treated as recorded time without events

usage: python calibrate.py <task_dir> <out.jsonl> <rep_start> <rep_end> [n_procs]
       CALIB_SPECS=hidden/dataset_4,...  restricts the parameter sets
       Re-running with the same out.jsonl resumes: finished (spec, rep) pairs are skipped.
"""
import json
import os
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TASK = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TASK / "solution"))
sys.path.insert(0, str(TASK / "authoring" / "provenance"))
sys.path.insert(0, str(TASK / "authoring" / "evidence"))
import estimate as E                    # noqa: E402
import exp_kernel_estimator as X        # noqa: E402
import generate_data as G               # noqa: E402

D = 3


def errors(A_hat, f_hat, A, f):
    A_hat = np.asarray(A_hat, float); A = np.asarray(A, float)
    return {"maxA": float(np.abs(A_hat - A).max()),
            "rho": float(np.max(np.abs(np.linalg.eigvals(A_hat))) - np.max(np.abs(np.linalg.eigvals(A)))),
            "maxf": float(np.abs(np.asarray(f_hat) - f).max())}


def soe_fit(t, c, sess, binidx, exposure, mass):
    _, A, mu = E.fit(t, c, sess, binidx, exposure, mass)
    f = 1.0 - (mu * exposure[None, :]).sum(1) / np.bincount(c, minlength=D)
    return A, np.clip(f, 0, 1)


def one(job):
    name, rep = job
    spec = dict(G.SPECS[name])
    rng = np.random.default_rng(1_000_003 * (rep + 1) + spec["seed"])
    sim = G.simulate(spec, rng)
    A_true = spec["A"]
    f_true = np.array([float(sim["trig"][sim["types"] == i].mean()) for i in range(D)])
    path = Path(tempfile.mkdtemp(prefix="hawkes_calib_"))
    G.write_dataset(path, sim)
    out = {"spec": name, "rep": rep, "n": int(len(sim["times"]))}
    try:
        r = E.estimate(str(path))
        out["oracle"] = errors(r["branching_matrix"], r["endogenous_fraction"], A_true, f_true)
        r = X.estimate(str(path))
        out["exp_kernel"] = errors(r["branching_matrix"], r["endogenous_fraction"], A_true, f_true)

        t, c, op, cl, win, ws = E.load(str(path))
        sess, ca, cb, cn = E.comp_offsets(t, op, cl, win, ws)
        mass = E.kernel_mass(t, c, ca, cb, cn)
        bi, ex = E.bins_and_exposure(t, sess, op, cl, win, ws, 1)
        out["const"] = errors(*soe_fit(t, c, sess, bi, ex, mass), A_true, f_true)

        K = 13
        bi13, _ = E.bins_and_exposure(t, sess, op, cl, win, ws, K)
        ex_ps = np.zeros(len(op) * K)
        for s in range(len(op)):
            sel = ws == s
            _, e = E.bins_and_exposure(t[:1], np.array([0]), op[s:s + 1], cl[s:s + 1], win[sel],
                                       np.zeros(sel.sum(), int), K)
            ex_ps[s * K:(s + 1) * K] = e
        out["per_session"] = errors(*soe_fit(t, c, sess, sess * K + bi13, ex_ps, mass), A_true, f_true)

        full = np.column_stack([op, cl]); fws = np.arange(len(op))
        s2, ca2, cb2, cn2 = E.comp_offsets(t, op, cl, full, fws)
        bi2, ex2 = E.bins_and_exposure(t, s2, op, cl, full, fws, 26)
        out["gaps_ignored"] = errors(*soe_fit(t, c, s2, bi2, ex2, E.kernel_mass(t, c, ca2, cb2, cn2)), A_true, f_true)
    finally:
        shutil.rmtree(path, ignore_errors=True)
    return out


if __name__ == "__main__":
    out_path, r0, r1 = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    only = [x for x in os.environ.get("CALIB_SPECS", "").split(",") if x]
    done = set()                                   # resume: skip replicates already in the output
    if os.path.exists(out_path):
        with open(out_path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    done.add((r["spec"], r["rep"]))
                except (ValueError, KeyError):
                    pass
    jobs = [(name, rep) for rep in range(r0, r1) for name in G.SPECS
            if (not only or name in only) and (name, rep) not in done]
    print(f"{len(done)} replicates already done, {len(jobs)} to run", flush=True)
    with Pool(nproc) as pool, open(out_path, "a") as fh:
        for res in pool.imap_unordered(one, jobs):
            fh.write(json.dumps(res) + "\n"); fh.flush()
