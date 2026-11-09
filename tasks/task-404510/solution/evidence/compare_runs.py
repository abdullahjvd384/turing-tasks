"""Compare the five verifier runs on the identical oracle artifact and the live correct alternatives; summarise the
controls; write nothing (the printout is the record: final_validation.sh S tees it to logs/final/compare_runs.txt).

usage: python3 compare_runs.py [--det DIR] [--controls-dir DIR] [--task DIR] [--answers FILE] [--results FILE ...]
  --det           determinism/ with run_1..run_5/{reward.txt,ctrf.json,diagnostics.json} (final_validation.sh A)
  --controls-dir  logs/final/controls/ with <name>/diagnostics.json per graded control (run_controls.py)
  --results       control_results*.json (run_controls.py; default: every control_results*.json next to this script)
Prints per run: reward, CTRF records and outcomes, sha256 of diagnostics.json, and whether they are identical; the
errors per hidden set of the reference and of each correct alternative, as a share of the tolerance; each alternative's
distance from the reference; the distance between the verifier's reference answers and the stored fit of the same code
outside the image (oracle_answers.json); every control's reward against its expected reward. Stdlib only.
Exit 1 on any difference, any missing record or any control that is not as expected.
"""
import argparse
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 40                                  # 4 session checks + 6 hidden datasets x 6 checks
ABS = ("alpha", "b_value", "triggered_fraction", "hidden_parent_fraction")
KEYS = ABS + ("missed_events",)

ap = argparse.ArgumentParser()
ap.add_argument("--det", type=Path, default=HERE / "determinism")
ap.add_argument("--controls-dir", type=Path, default=HERE / "logs" / "final" / "controls")
ap.add_argument("--task", type=Path, default=HERE.parents[2] / "tasks" / "task-404510")
ap.add_argument("--answers", type=Path, default=HERE / "oracle_answers.json")
ap.add_argument("--results", type=Path, nargs="*")
a = ap.parse_args()
TASK = a.task

# the tolerances exactly as tests/test_state.py states them
src = (TASK / "tests" / "test_state.py").read_text()
TOL = {k: float(re.search(rf"^{c} = ([0-9.]+)", src, re.M).group(1)) for k, c in
       (("alpha", "TOL_ALPHA"), ("b_value", "TOL_B"), ("triggered_fraction", "TOL_F"),
        ("missed_events", "TOL_M"), ("hidden_parent_fraction", "TOL_H"))}
print("tolerances (tests/test_state.py):", TOL, "(missed_events relative)")

ok = True
runs, outcomes, shas = {}, {}, {}
for r in range(1, 6):
    d = a.det / f"run_{r}"
    try:
        reward = (d / "reward.txt").read_text().strip()
        ctrf = json.loads((d / "ctrf.json").read_text())["results"]
        raw = (d / "diagnostics.json").read_bytes()
    except (OSError, ValueError, KeyError) as exc:
        print(f"run {r}: incomplete record in {d}: {exc}")
        ok = False
        continue
    names = [t["name"] for t in ctrf["tests"]]
    outcomes[r] = tuple((t["name"], t["status"]) for t in ctrf["tests"])
    shas[r] = hashlib.sha256(raw).hexdigest()
    runs[r] = json.loads(raw)
    print(f"run {r}: reward {reward}; CTRF tests {ctrf['summary']['tests']} passed {ctrf['summary']['passed']} failed "
          f"{ctrf['summary']['failed']}; unique names {len(set(names))}; any retries field > 0: "
          f"{any(t.get('retries') for t in ctrf['tests'])}; sha256(diagnostics.json) {shas[r][:16]}")
    ok &= reward == "1" and ctrf["summary"]["tests"] == N and len(set(names)) == N and ctrf["summary"]["failed"] == 0
same = len(runs) == 5 and len(set(outcomes.values())) == 1 and len(set(shas.values())) == 1
print("identical rewards, CTRF outcomes and diagnostics.json in all five runs:", same)
ok &= same


def errors(rec):
    """Error of each quantity as a share of its tolerance (absolute; relative for missed_events)."""
    e = dict(rec["abs_error"], **rec["rel_error"])
    return [e[k] / TOL[k] for k in KEYS]


def table(label, rec):
    print(f"\n{label}: error / tolerance for {' / '.join(KEYS)} per hidden set (1 = at the bound)")
    w = [0.0] * len(KEYS)
    for k in sorted(rec):
        if rec[k].get("contract") == "ok":
            row = errors(rec[k]); w = [max(x, y) for x, y in zip(w, row)]
            print(f"  {k}: " + " / ".join(f"{x:.3f}" for x in row))
        else:
            print(f"  {k}: {rec[k].get('contract')}")
            w = [float("inf")] * len(KEYS)
    print("  worst: " + " / ".join(f"{x:.3f}" for x in w))


def parts(o):
    return [float(o[k]) for k in KEYS]


def dist(x, y, truth):
    """|difference| per quantity; missed_events relative to the true number."""
    d = [abs(p - q) for p, q in zip(parts(x), parts(y))]
    d[-1] /= truth["missed_events"]
    return d


truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
ref = runs.get(min(runs)) if runs else None
if ref is not None:
    table("reference, live (verifier run %d; the five runs are compared above)" % min(runs), ref)
for name in ("independent", "exact_variant"):
    p = a.controls_dir / name / "diagnostics.json"
    if not p.exists():
        print(f"\n{name}: no live verifier run recorded ({p})")
        ok = False
        continue
    alt = json.loads(p.read_text())
    table(f"{name}, live", alt)
    if ref is None:
        continue
    print("  distance from the reference: |difference| of " + " / ".join(KEYS) + " (missed_events over the true number)")
    W = [0.0] * len(KEYS)
    for k in sorted(alt):
        if alt[k].get("contract") != "ok" or ref[k].get("contract") != "ok":
            print(f"    {k}: contract failed")
            continue
        row = dist(alt[k]["output"], ref[k]["output"], truth[k])
        W = [max(x, y) for x, y in zip(W, row)]
        print(f"    {k}: " + " / ".join(f"{x:.4f}" for x in row))
    print("    largest: " + " / ".join(f"{x:.4f}" for x in W))

if ref is not None and a.answers.exists():
    sha = {k: hashlib.sha256((TASK / "tests" / "data" / k / "hidden_catalog.csv").read_bytes()).hexdigest()
           for k in sorted(ref)}
    local = json.loads(a.answers.read_text())
    print("\nreference, verifier image vs the stored fit of the same code and seed outside the image "
          "(oracle_answers.json): |difference| of " + " / ".join(KEYS))
    W = [0.0] * len(KEYS)
    for k in sorted(ref):
        if sha[k] not in local:
            print(f"    {k}: no stored fit")
            continue
        row = dist(ref[k]["output"], local[sha[k]], truth[k])
        W = [max(x, y) for x, y in zip(W, row)]
        print(f"    {k}: " + " / ".join(f"{x:.4f}" for x in row))
    print("    largest: " + " / ".join(f"{x:.4f}" for x in W))

files = a.results if a.results is not None else [Path(p) for p in sorted(glob.glob(str(HERE / "control_results*.json")))]
merged = {}
for f in files:
    for name, r in json.loads(Path(f).read_text()).items():
        merged[name] = (r, Path(f).name)
if merged:
    print("\ncontrols (real verifier image): reward / expected / CTRF records / reward.json present / source")
    for name, (r, f) in sorted(merged.items()):
        flag = "ok" if r["as_expected"] and r["ctrf_records_unique"] == N else "NOT AS EXPECTED"
        print(f"  {name:18s} {r['reward']:>3s} / {r['expected_reward']} / {r['ctrf_records_unique']} / "
              f"{r['reward_json_present']} / {f}  {flag}")
        ok &= flag == "ok"
print("\nALL AS EXPECTED" if ok else "\nDIFFERENCES OR MISSING RECORDS: see above")
sys.exit(0 if ok else 1)
