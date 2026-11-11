"""Summary of the final validation of #392708 (run from solution/evidence/): the offline oracle run, the five
verifier runs on the offline oracle artifact (determinism/run_k), the two correct alternatives run live
(alternatives_results.json, logs/<name>/), the controls (control_results.json) -> final_validation.txt, plus the
reference-vs-truth table of run 1.

usage: python3 compare_runs.py ../../tests/data/ground_truth.json TOL_B TOL_ALPHA TOL_F
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
truth = json.loads(Path(sys.argv[1]).read_text())
TOL = tuple(float(x) for x in sys.argv[2:5])
KEYS = ("reaction_matrix_max", "impact_exponent", "endogenous_fraction_max")
L = []


def worst(dg):
    return [max(v["abs_error"][k] for v in dg.values()) for k in KEYS]


L.append("== offline oracle run (offline_oracle.txt)")
L += [ln for ln in (HERE / "offline_oracle.txt").read_text().splitlines()[2:6]]
L.append("")
L.append("== five verifier runs on the offline oracle artifact (determinism/run_1 .. run_5)")
hashes, outcomes = set(), set()
for k in range(1, 6):
    d = HERE / "determinism" / f"run_{k}"
    r = json.loads((d / "result.json").read_text())
    h = hashlib.sha256((d / "diagnostics.json").read_bytes()).hexdigest()
    hashes.add(h)
    ctrf = json.loads((d / "ctrf.json").read_text())
    outcomes.add(tuple(sorted((t["name"], t["status"]) for t in ctrf["results"]["tests"])))
    rs = r.get("run_seconds", {})
    L.append(f"run_{k}: reward {r['reward']}, {r['n_passed']} passed / {r['n_failed']} failed, CTRF records "
             f"{r['ctrf_records']} ({r['ctrf_records_unique']} distinct), docker exit {r['docker_exit']}, "
             f"reward.json present: {r['reward_json_present']}, {r['seconds']} s; per-dataset run "
             f"{min(rs.values()):.0f}-{max(rs.values()):.0f} s; diagnostics sha256 {h[:16]}")
L.append(f"distinct diagnostics.json across the five runs: {len(hashes)}; distinct CTRF outcome sets: {len(outcomes)}")
diag = json.loads((HERE / "determinism" / "run_1" / "diagnostics.json").read_text())
L.append("oracle worst errors (matrix entry / impact exponent / endogenous fraction): "
         + " / ".join(f"{x:.4f}" for x in worst(diag)) + "   tolerances " + " / ".join(f"{x:.3f}" for x in TOL))
L.append("")
L.append("== correct alternatives, run LIVE from their original files (never replayed); limit 600 s per run")
alts = json.loads((HERE / "alternatives_results.json").read_text())
ref_out = {ds: v["output"] for ds, v in diag.items()}
for name, r in alts.items():
    dg = json.loads((HERE / "logs" / name / "diagnostics.json").read_text())
    dist = [0.0, 0.0, 0.0]
    for ds, v in dg.items():
        A = np.array(v["output"]["reaction_matrix"], float)
        B = np.array(ref_out[ds]["reaction_matrix"], float)
        a1, a2 = float(v["output"]["impact_exponent"]), float(ref_out[ds]["impact_exponent"])
        f1 = np.array(v["output"]["endogenous_fraction"], float)
        f2 = np.array(ref_out[ds]["endogenous_fraction"], float)
        dist = [max(dist[0], abs(A - B).max()), max(dist[1], abs(a1 - a2)), max(dist[2], abs(f1 - f2).max())]
    rs = r.get("run_seconds", {})
    L.append(f"{name}: reward {r['reward']}, {r['n_passed']} passed / {r['n_failed']} failed, CTRF records "
             f"{r['ctrf_records']}, {r['seconds']} s in all")
    L.append("    per-dataset run seconds (setup + program + cleanup): "
             + ", ".join(f"{ds} {s:.0f}" for ds, s in sorted(rs.items())) + f"; longest {max(rs.values()):.0f} s")
    L.append("    worst errors " + " / ".join(f"{x:.4f}" for x in worst(dg))
             + "; largest distance from the reference " + " / ".join(f"{x:.4f}" for x in dist))
    for ds in sorted(dg):
        e = dg[ds]["abs_error"]
        L.append(f"      {ds}: " + " / ".join(f"{e[k]:.4f}" for k in KEYS))
L.append("")
ctl_path = HERE / "control_results.json"
if ctl_path.exists():
    L.append("== controls (control_results.json)")
    ctl = json.loads(ctl_path.read_text())
    bad = 0
    for name, r in ctl.items():
        ok = r.get("as_expected")
        bad += not ok
        L.append(f"{name:20s} expected {r['expected_reward']} reward {r['reward']}  failed {r['n_failed']} of "
                 f"{r['n_failed'] + r['n_passed']}  records {r.get('ctrf_records')}  {'ok' if ok else 'NOT AS EXPECTED'}")
    L.append(f"controls not as expected: {bad}")
    L.append("")
L.append("== reference vs truth (run 1): set | matrix max err | alpha est / true | fractions est / true")
for ds, v in sorted(diag.items()):
    f = [float(x) for x in v["output"]["endogenous_fraction"]]
    L.append(f"| {ds} | {v['abs_error']['reaction_matrix_max']:.3f} | {float(v['output']['impact_exponent']):.3f} / "
             f"{truth[ds]['impact_exponent']:.3f} | " + " ".join(f"{x:.3f}" for x in f) + " / "
             + " ".join(f"{x:.3f}" for x in truth[ds]["endogenous_fraction"]) + " |")
(HERE / "final_validation.txt").write_text("\n".join(L) + "\n", newline="\n", encoding="utf-8")
print("\n".join(L))
