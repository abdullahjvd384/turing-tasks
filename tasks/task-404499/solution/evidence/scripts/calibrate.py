"""Monte Carlo calibration of the tolerances for #404499 (never uploaded).

The shipped generator (tasks/task-404499/tests/generate_data.py) simulates FRESH realisations of every hidden and
development spec (seed = spec seed + 100000 * r, r = 1..K; the shipped seeds are r = 0 and are never used here),
and the shipped reference (tasks/task-404499/solution/estimate.py) is run on each, exactly as in the verifier
(same code path, same time guard). One JSON line per run.

usage: python calibrate.py <out.jsonl> <worker> <n_workers> <K_hidden> <K_dev> [method: ref | twoexp] [spec,spec]
(twoexp = the comparator solution/evidence/twoexp_comparator.py)
"""
import json
import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "tasks", "task-404499")
sys.path.insert(0, os.path.join(TASK, "tests"))
sys.path.insert(0, os.path.join(TASK, "solution"))
import estimate as ref  # noqa: E402
sys.path.insert(0, os.path.join(TASK, "solution", "evidence"))
import twoexp_comparator as twoexp  # noqa: E402
import generate_data as gd  # noqa: E402


def jobs(k_hidden, k_dev):
    out = []
    for name in gd.SPECS:
        K = k_hidden if name.startswith("hidden") else k_dev
        for r in range(1, K + 1):
            out.append((name, r))
    return out


def main():
    out, w, nw, kh, kd = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    method = sys.argv[6] if len(sys.argv) > 6 else "ref"
    only = sys.argv[7].split(",") if len(sys.argv) > 7 else None      # restrict to these spec names
    problem = twoexp.TwoExpProblem if method == "twoexp" else None
    done = set()
    if os.path.exists(out):
        for line in open(out, encoding="utf-8"):
            r = json.loads(line); done.add((r["spec"], r["rep"], r.get("method", "ref")))
    jl = [j for j in jobs(kh, kd) if only is None or j[0] in only]
    for idx, (name, r) in enumerate(jl):
        if idx % nw != w or (name, r, method) in done:
            continue
        spec = gd.SPECS[name]
        sim = gd.simulate(spec, np.random.default_rng(spec["seed"] + 100000 * r))
        truth = gd.truth_record(spec, sim)
        t0 = time.time()
        est, diag = ref.estimate(sim["counts"], sim["mask"], t0 + ref.TIME_GUARD, problem=problem)
        sec = time.time() - t0
        A = np.array(est["branching_matrix"]); At = np.array(truth["branching_matrix"])
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        rec = dict(spec=name, method=method, rep=r, seed=spec["seed"] + 100000 * r, sec=round(sec, 1), est=est, diag=diag,
                   truth=dict(A=truth["branching_matrix"], rho=truth["spectral_radius"],
                              f=truth["endogenous_fraction"], n_recorded=truth["n_recorded"]),
                   err=dict(A=(A - At).tolist(), rho=rho - truth["spectral_radius"],
                            f=(np.array(est["endogenous_fraction"]) - np.array(truth["endogenous_fraction"])).tolist()))
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{name} {method} r{r} {sec:6.1f}s dA {np.abs(A - At).max():.3f} drho {rec['err']['rho']:+.3f} "
              f"df {np.abs(rec['err']['f']).max():.3f} nit {diag['nit']}", flush=True)


if __name__ == "__main__":
    main()
