"""Summary of the final validation of #392870 (news-spike-reflexivity): the offline oracle run
(offline_oracle.txt), the five verifier runs on the offline oracle artifact (determinism/run_1 .. run_5: rewards, CTRF
outcomes and diagnostics.json compared), the two correct alternatives run live (alternatives_results.json,
logs/<name>/), the controls (control_results.json) -> final_validation.txt, plus the reference-vs-truth table of run 1.
Tolerances are read from tests/test_state.py; the checks per hidden dataset are counted from the test_* methods
of _DatasetChecks there.

alternatives_results.json is written by: CONTROLS_OUT=alternatives_results.json python run_controls.py <task_dir>
alt_ar alt_mmpp (logs/alt_ar/, logs/alt_mmpp/ hold their diagnostics.json).

usage: python compare_runs.py [task_dir]
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
src = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
TOL = []
for k in ("TOL_A", "TOL_RHO", "TOL_F", "TOL_N"):
    m = re.search(rf"^{k} = ([0-9.]+)\s*(#.*)?$", src, re.M)
    TOL.append(float(m.group(1)) if m else float("nan"))
KEYS = ("branching_matrix_max", "spectral_radius", "endogenous_fraction_max", "news_fraction_max")
OUT_KEYS = ("branching_matrix", "endogenous_fraction", "news_fraction")
_body = src.split("class _DatasetChecks", 1)[1].split("\nclass ", 1)[0] if "class _DatasetChecks" in src else ""
CHECKS_PER_DATASET = len(re.findall(r"^    def test_\w+\(", _body, re.M))
N_DATASETS = len(truth)
N_GLOBAL = len(re.findall(r"^def test_\w+\(", src, re.M))
N_TESTS = N_GLOBAL + N_DATASETS * CHECKS_PER_DATASET
_m = re.search(r"^CALL_TIMEOUT_SEC = ([0-9.]+)", src, re.M)
CALL_TIMEOUT_SEC = _m.group(1) if _m else "?"
L = []
problems = []


def worst(dg):
    return [max(v["abs_error"][k] for v in dg.values() if "abs_error" in v) for k in KEYS]


def fmt(xs, p=4):
    return " / ".join(f"{x:.{p}f}" for x in xs)


L.append("== offline oracle run (offline_oracle.txt)")
L += [ln for ln in (HERE / "offline_oracle.txt").read_text().splitlines()[2:6]]
L.append("")
L.append("== five verifier runs on the offline oracle artifact (determinism/run_1 .. run_5)")
hashes, outcomes, rewards, records = set(), set(), set(), set()
for k in range(1, 6):
    d = HERE / "determinism" / f"run_{k}"
    r = json.loads((d / "result.json").read_text())
    h = hashlib.sha256((d / "diagnostics.json").read_bytes()).hexdigest()
    hashes.add(h); rewards.add(r["reward"]); records.add(r["ctrf_records"])
    ctrf = json.loads((d / "ctrf.json").read_text())
    outcomes.add(tuple(sorted((t["name"], t["status"]) for t in ctrf["results"]["tests"])))
    L.append(f"run_{k}: reward {r['reward']}, {r['n_passed']} passed / {r['n_failed']} failed, CTRF records "
             f"{r['ctrf_records']} ({r['ctrf_records_unique']} distinct), docker exit {r['docker_exit']}, "
             f"reward.json present: {r['reward_json_present']}, {r['seconds']} s (cpus {r.get('cpuset') or 'any'}); "
             f"diagnostics sha256 {h[:16]}")
L.append(f"distinct rewards: {sorted(rewards)}; distinct diagnostics.json across the five runs: {len(hashes)}; "
         f"distinct CTRF outcome sets: {len(outcomes)}")
L.append(f"expected tests per run: {N_TESTS} ({N_GLOBAL} global + {N_DATASETS} datasets x {CHECKS_PER_DATASET} checks); "
         f"CTRF records per run: {sorted(records)}")
if rewards != {"1"} or len(hashes) != 1 or len(outcomes) != 1:
    problems.append("the five oracle runs differ or do not all score 1")
if records != {N_TESTS}:
    problems.append(f"CTRF records per run {sorted(records)} != {N_TESTS}")
diag = json.loads((HERE / "determinism" / "run_1" / "diagnostics.json").read_text())
L.append("oracle worst errors (matrix entry / spectral radius / endogenous / news): " + fmt(worst(diag))
         + "   tolerances " + fmt(TOL, 3))
L.append("")
alt_path = HERE / "alternatives_results.json"
if alt_path.exists():
    L.append(f"== correct alternatives, run LIVE in the verifier (never replayed); limit {CALL_TIMEOUT_SEC} s per run")
    alts = json.loads(alt_path.read_text())
    ref_out = {ds: v["output"] for ds, v in diag.items()}
    for name, r in alts.items():
        dg = json.loads((HERE / "logs" / name / "diagnostics.json").read_text())
        dist = [0.0, 0.0, 0.0]
        for ds, v in dg.items():
            for c, key in enumerate(OUT_KEYS):
                a = np.array(v["output"][key], float); b = np.array(ref_out[ds][key], float)
                dist[c] = max(dist[c], float(np.abs(a - b).max()))
        L.append(f"{name}: reward {r['reward']}, {r['n_passed']} passed / {r['n_failed']} failed, CTRF records "
                 f"{r['ctrf_records']}, {r['seconds']} s in all (cpus {r.get('cpuset') or 'any'})")
        L.append("    worst errors " + fmt(worst(dg)) + "; largest distance from the reference (matrix / "
                 "endogenous / news) " + fmt(dist))
        for ds in sorted(dg):
            if "abs_error" in dg[ds]:
                L.append(f"      {ds}: " + fmt(dg[ds]["abs_error"][k] for k in KEYS))
        if r["reward"] != "1":
            problems.append(f"alternative {name} reward {r['reward']}")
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
                 f"{r['n_failed'] + r['n_passed']}  records {r.get('ctrf_records')}  {r.get('graded', '')}  "
                 f"{'ok' if ok else 'NOT AS EXPECTED'}")
    L.append(f"controls not as expected: {bad}")
    if bad:
        problems.append(f"{bad} controls not as expected")
    L.append("")
L.append("== reference vs truth (run 1): set | matrix max err | spectral radius est / true | endogenous est / true "
         "| news est / true")
for ds, v in sorted(diag.items()):
    if "abs_error" not in v:
        L.append(f"| {ds} | contract: {v.get('contract')} |")
        continue
    A = np.array(v["output"]["branching_matrix"], float)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    f = [float(x) for x in v["output"]["endogenous_fraction"]]
    n = [float(x) for x in v["output"]["news_fraction"]]
    L.append(f"| {ds} | {v['abs_error']['branching_matrix_max']:.3f} | {rho:.3f} / {truth[ds]['spectral_radius']:.3f} | "
             + " ".join(f"{x:.3f}" for x in f) + " / " + " ".join(f"{x:.3f}" for x in truth[ds]["endogenous_fraction"])
             + " | " + " ".join(f"{x:.3f}" for x in n) + " / " + " ".join(f"{x:.3f}" for x in truth[ds]["news_fraction"])
             + " |")
L.append("")
L.append("ALL AS EXPECTED" if not problems else "PROBLEMS: " + "; ".join(problems))
(HERE / "final_validation.txt").write_text("\n".join(L) + "\n", newline="\n", encoding="utf-8")
print("\n".join(L))
