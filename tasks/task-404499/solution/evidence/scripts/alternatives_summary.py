"""Worst errors of the live-graded correct alternatives and their distance from the reference (README, Controls).
usage: python alternatives_summary.py > evidence/alternatives_and_runs.txt (appends the determinism summary if present)"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(HERE, "evidence")
oracle = json.load(open(os.path.join(EV, "oracle_answers.json")))
truth = json.load(open(os.path.join(HERE, "..", "..", "tasks", "task-404499", "tests", "data", "ground_truth.json")))
by_ds = {v["dataset"]: v for v in oracle.values()}
res = json.load(open(os.path.join(EV, "control_results.json")))


def arr(x):
    return np.array([[float(v) for v in r] for r in x]) if isinstance(x[0], list) else np.array([float(v) for v in x])


print("Correct alternatives graded live by the real verifier image (2 CPUs, 4096 MB):")
for name in ("twoexp", "wide_block"):
    d = json.load(open(os.path.join(EV, "logs", "controls", name, "diagnostics.json")))
    worst = np.max([[d[k]["abs_error"]["branching_matrix_max"], d[k]["abs_error"]["spectral_radius"],
                     d[k]["abs_error"]["endogenous_fraction_max"]] for k in d], axis=0)
    dist = []
    for k in sorted(d):
        A = arr(d[k]["output"]["branching_matrix"]); f = arr(d[k]["output"]["endogenous_fraction"])
        Ao = np.array(by_ds[k]["branching_matrix"]); fo = np.array(by_ds[k]["endogenous_fraction"])
        dist.append((np.abs(A - Ao).max(), abs(max(abs(np.linalg.eigvals(A))) - max(abs(np.linalg.eigvals(Ao)))),
                     np.abs(f - fo).max()))
    dist = np.max(dist, axis=0)
    r = res[name]
    print(f"  {name}: reward {r['reward']}, {r['n_failed']} of {r['n_failed'] + r['n_passed']} checks failed, "
          f"{r['seconds']:.0f} s for the six datasets; worst errors {worst[0]:.3f} / {worst[1]:.3f} / {worst[2]:.3f}; "
          f"largest distance from the reference {dist[0]:.3f} / {dist[1]:.3f} / {dist[2]:.3f} "
          f"(matrix entry / spectral radius / fraction)")
print("\nReference on the shipped hidden files (oracle_answers.json, the shipped code path):")
for k in sorted(by_ds):
    v = by_ds[k]; t = truth[k]
    A = np.array(v["branching_matrix"]); At = np.array(t["branching_matrix"])
    print(f"  {k}: errors {np.abs(A - At).max():.3f} / {abs(max(abs(np.linalg.eigvals(A))) - t['spectral_radius']):.3f} / "
          f"{np.abs(np.array(v['endogenous_fraction']) - t['endogenous_fraction']).max():.3f}, {v['seconds']:.0f} s "
          f"(local, loaded machine)")
