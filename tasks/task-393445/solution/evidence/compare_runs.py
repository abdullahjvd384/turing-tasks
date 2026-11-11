"""Summary of the final validation (run from the evidence directory): the five verifier runs on the offline oracle
artifact (determinism/run_k), the live correct alternatives (alternatives_results.json, logs/<name>/), the controls
(control_results.json) -> final_validation.txt, plus the reference-vs-truth table of run 1.

usage: python3 compare_runs.py <path to tests/data/ground_truth.json>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
truth = json.loads(Path(sys.argv[1]).read_text())
KEYS = ("branching_matrix_max", "spectral_radius", "endogenous_fraction_max", "fast_share_max")
rho = lambda M: float(max(abs(np.linalg.eigvals(np.asarray(M, float)))))  # noqa: E731


def worst(dg):
    return [max(v["abs_error"][k] for v in dg.values()) for k in KEYS]


L = ["== five verifier runs on the offline oracle artifact (determinism/run_1 .. run_5)"]
hashes = set()
for k in range(1, 6):
    d = HERE / "determinism" / f"run_{k}"
    r = json.loads((d / "result.json").read_text())
    h = hashlib.sha256((d / "diagnostics.json").read_bytes()).hexdigest()
    hashes.add(h)
    L.append(f"run_{k}: reward {r['reward']}, {r['n_passed']} passed / {r['n_failed']} failed, CTRF records "
             f"{r['ctrf_records']} ({r['ctrf_records_unique']} distinct), docker exit {r['docker_exit']}, "
             f"reward.json present: {r['reward_json_present']}, {r['seconds']} s, diagnostics sha256 {h[:16]}")
L.append(f"distinct diagnostics.json across the five runs: {len(hashes)}")
diag = json.loads((HERE / "determinism" / "run_1" / "diagnostics.json").read_text())
L.append("oracle worst errors (matrix entry / spectral radius / endogenous fraction / fast share): "
         + " / ".join(f"{x:.4f}" for x in worst(diag)))
L.append("")
L.append("== correct alternatives, run live from their original files")
alts = json.loads((HERE / "alternatives_results.json").read_text())
ref = {ds: v["output"] for ds, v in diag.items()}
for name, r in alts.items():
    dg = json.loads((HERE / "logs" / name / "diagnostics.json").read_text())
    dist = [0.0] * 4
    for ds, v in dg.items():
        o, q = v["output"], ref[ds]
        A, B = np.asarray(o["branching_matrix"], float), np.asarray(q["branching_matrix"], float)
        dist = [max(dist[0], float(np.abs(A - B).max())), max(dist[1], abs(rho(A) - rho(B))),
                max(dist[2], float(np.abs(np.asarray(o["endogenous_fraction"], float)
                                          - np.asarray(q["endogenous_fraction"], float)).max())),
                max(dist[3], float(np.abs(np.asarray(o["fast_share"], float) - np.asarray(q["fast_share"], float)).max()))]
    L.append(f"{name}: reward {r['reward']}, {r['n_passed']} passed / {r['n_failed']} failed, {r['seconds']} s; worst "
             "errors " + " / ".join(f"{x:.4f}" for x in worst(dg)) + "; largest distance from the reference "
             + " / ".join(f"{x:.4f}" for x in dist))
L.append("")
L.append("== controls (control_results.json)")
ctl = json.loads((HERE / "control_results.json").read_text())
bad = 0
for name, r in ctl.items():
    ok = r.get("as_expected")
    bad += not ok
    L.append(f"{name:22s} expected {r['expected_reward']} reward {r['reward']}  failed {r['n_failed']} of "
             f"{r['n_failed'] + r['n_passed']}  {'ok' if ok else 'NOT AS EXPECTED'}")
L.append(f"controls not as expected: {bad}")
L.append("")
L.append("== reference vs truth (run 1): set | matrix max err | radius est/true | fraction max err | fast share est / true")
for ds, v in diag.items():
    o = v["output"]
    L.append(f"| {ds} | {v['abs_error']['branching_matrix_max']:.3f} | {rho(o['branching_matrix']):.3f} / "
             f"{truth[ds]['spectral_radius']:.3f} | {v['abs_error']['endogenous_fraction_max']:.3f} | "
             f"{', '.join(f'{float(x):.3f}' for x in o['fast_share'])} / "
             f"{', '.join(f'{x:.3f}' for x in truth[ds]['fast_share'])} |")
(HERE / "final_validation.txt").write_text("\n".join(L) + "\n", newline="\n")
print("\n".join(L))
