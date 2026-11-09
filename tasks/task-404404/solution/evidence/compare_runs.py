"""Summary of the final validation (run from solution/evidence/): the five verifier runs on the offline oracle
artifact (determinism/run_k), the live correct alternatives (alternatives_results.json, logs/<name>/), the controls
(control_results.json) -> final_validation.txt, plus the reference-vs-truth table of run 1.

usage: python3 compare_runs.py ../../tests/data/ground_truth.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
truth = json.loads(Path(sys.argv[1]).read_text())
L = []
L.append("== five verifier runs on the offline oracle artifact (determinism/run_1 .. run_5)")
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


def worst(dg):
    keys = ("response_matrix_max", "spectral_radius", "response_fraction_max", "salience_variance_rel")
    return [max(v["abs_error"][key] for v in dg.values()) for key in keys]


L.append("oracle worst errors (matrix / radius / shares / relative variance): "
         + " / ".join(f"{x:.4f}" for x in worst(diag)))
L.append("")
L.append("== correct alternatives, run live from their original files")
alts = json.loads((HERE / "alternatives_results.json").read_text())
ref_out = {ds: v["output"] for ds, v in diag.items()}
for name, r in alts.items():
    dg = json.loads((HERE / "logs" / name / "diagnostics.json").read_text())
    dist = [0.0, 0.0, 0.0, 0.0]
    for ds, v in dg.items():
        A = np.array(v["output"]["response_matrix"], float); B = np.array(ref_out[ds]["response_matrix"], float)
        rho = lambda M: float(max(abs(np.linalg.eigvals(M))))
        f1 = np.array(v["output"]["response_fraction"], float); f2 = np.array(ref_out[ds]["response_fraction"], float)
        V1, V2 = float(v["output"]["salience_variance"]), float(ref_out[ds]["salience_variance"])
        dist = [max(dist[0], abs(A - B).max()), max(dist[1], abs(rho(A) - rho(B))), max(dist[2], abs(f1 - f2).max()),
                max(dist[3], abs(V1 - V2) / V2)]
    L.append(f"{name}: reward {r['reward']}, {r['n_passed']} passed / {r['n_failed']} failed, {r['seconds']} s; worst "
             f"errors " + " / ".join(f"{x:.4f}" for x in worst(dg)) + "; largest distance from the reference "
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
L.append("== reference vs truth (run 1): set | matrix max err | radius est/true | shares max err | variance est/true")
for ds, v in diag.items():
    A = np.array(v["output"]["response_matrix"], float)
    rho = float(max(abs(np.linalg.eigvals(A))))
    L.append(f"| {ds} | {v['abs_error']['response_matrix_max']:.3f} | {rho:.3f} / {truth[ds]['spectral_radius']:.3f} | "
             f"{v['abs_error']['response_fraction_max']:.3f} | {float(v['output']['salience_variance']):.3f} / "
             f"{truth[ds]['salience_variance']:.3f} |")
(HERE / "final_validation.txt").write_text("\n".join(L) + "\n", newline="\n")
print("\n".join(L))
