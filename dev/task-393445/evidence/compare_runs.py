"""Compare the five verifier runs on the identical oracle artifact and summarise the live correct alternatives and the
controls of task 393445 (stdlib only).

usage: python compare_runs.py <logs/final dir> <task dir>
Reads <logs/final>/det_1..det_5 (verifier_runs.py), <logs/final>/controls/<name>/diagnostics.json and
control_results.json (run_controls.py), the tolerances TOL_* from tests/test_state.py and, when present,
oracle_answers.json (the stored fits of the reference outside the image). Prints per run: reward, CTRF records and
outcomes, sha256 of diagnostics.json; whether rewards, CTRF outcomes and diagnostics.json are identical in all five
runs; the errors per hidden set of the reference and of each correct alternative (and their ratio to the tolerance);
each alternative's distance from the reference; the reference in the image vs its stored fit outside the image; the
controls not as expected. Writes the same text to <logs/final>/alternatives_and_runs.txt. Exit 1 on any difference.
"""
import ast
import cmath
import hashlib
import json
import re
import sys
from pathlib import Path

OUT, TASK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
EVID = Path(__file__).resolve().parent
SRC = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
TOL = {k: float(v) for k, v in re.findall(r"^(TOL_[A-Z]+)\s*=\s*([0-9.eE+-]+)", SRC, re.M)}
KEYS = ("response_matrix_max", "spectral_radius", "salience_variance_rel", "latency_exponent")
TOLS = (TOL.get("TOL_A"), TOL.get("TOL_RHO"), TOL.get("TOL_V"), TOL.get("TOL_B"))
COLS = "max |A error| / |rho error| / relative |V error| / |beta error|"
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def expected_records():
    """Module-level test functions + (methods of _DatasetChecks) x (its subclasses), from the test module's AST."""
    tree = ast.parse(SRC)
    module = sum(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in tree.body)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    base = next((c for c in classes if c.name == "_DatasetChecks"), None)
    methods = sum(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in base.body) if base else 0
    subs = sum(any(isinstance(b, ast.Name) and b.id == "_DatasetChecks" for b in c.bases) for c in classes)
    return module + methods * subs


def rho(M):
    """Spectral radius of a 3x3 matrix: roots of the characteristic polynomial (Durand-Kerner)."""
    a = [[float(x) for x in r] for r in M]
    tr = a[0][0] + a[1][1] + a[2][2]
    c2 = (a[0][0] * a[1][1] - a[0][1] * a[1][0] + a[0][0] * a[2][2] - a[0][2] * a[2][0]
          + a[1][1] * a[2][2] - a[1][2] * a[2][1])
    det = (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
           + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    p = lambda z: ((z - tr) * z + c2) * z - det
    z = [complex(0.4, 0.9) ** k * (1 + abs(tr) + abs(c2) + abs(det)) for k in range(3)]
    for _ in range(500):
        z = [z[i] - p(z[i]) / ((z[i] - z[(i + 1) % 3]) * (z[i] - z[(i + 2) % 3]) or 1e-300) for i in range(3)]
    return max(abs(x) for x in z)


def parts(o):
    return ([[float(x) for x in r] for r in o["response_matrix"]], float(o["salience_variance"]),
            float(o["latency_exponent"]))


def dist(a, b, v_true):
    return [max(abs(x - y) for ra, rb in zip(a[0], b[0]) for x, y in zip(ra, rb)), abs(rho(a[0]) - rho(b[0])),
            abs(a[1] - b[1]) / v_true, abs(a[2] - b[2])]


def fmt(row):
    return " / ".join(f"{x:.4f}" for x in row)


def table(label, rec):
    say(f"\n{label}: {COLS} per hidden set (tolerances {fmt(TOLS) if None not in TOLS else TOL})")
    worst = [0.0] * 4
    good = True
    for k in sorted(rec):
        e = rec[k].get("abs_error")
        if e:
            row = [float(e[key]) for key in KEYS]
            worst = [max(w, x) for w, x in zip(worst, row)]
            say(f"  {k}: {fmt(row)}")
        else:
            say(f"  {k}: contract: {rec[k].get('contract')}")
            good = False
    say(f"  worst: {fmt(worst)}")
    if None not in TOLS:
        ratio = [w / t for w, t in zip(worst, TOLS)]
        say(f"  worst / tolerance: {fmt(ratio)}")
        good &= max(ratio) <= 1
    return good


ok = True
N = expected_records()
outcomes, shas, runs = {}, {}, {}
say(f"== five verifier runs on the offline oracle artifact ({OUT / 'det_<k>'}); expected CTRF records: {N}")
for r in range(1, 6):
    d = OUT / f"det_{r}"
    if not (d / "ctrf.json").exists() or not (d / "diagnostics.json").exists():
        say(f"run {r}: MISSING ({d})"); ok = False; continue
    res = json.loads((d / "result.json").read_text(encoding="utf-8")) if (d / "result.json").exists() else {}
    reward = (d / "reward.txt").read_text(encoding="utf-8").strip() if (d / "reward.txt").exists() else "missing"
    ctrf = json.loads((d / "ctrf.json").read_text(encoding="utf-8"))["results"]
    names = [t["name"] for t in ctrf["tests"]]
    outcomes[r] = tuple((t["name"], t["status"]) for t in ctrf["tests"])
    raw = (d / "diagnostics.json").read_bytes()
    shas[r] = hashlib.sha256(raw).hexdigest()
    runs[r] = json.loads(raw)
    s = ctrf["summary"]
    say(f"run {r}: reward {reward} (Harbor precedence: {res.get('reward', '?')}, reward.json present "
        f"{res.get('reward_json_present', '?')}); CTRF tests {s['tests']} passed {s['passed']} failed {s['failed']}; "
        f"distinct names {len(set(names))}; retries > 0: {any(t.get('retries') for t in ctrf['tests'])}; "
        f"{res.get('seconds', '?')} s; docker exit {res.get('docker_exit', '?')}; sha256(diagnostics.json) {shas[r][:16]}")
    ok &= (reward == "1" and str(res.get("reward", "1")) == "1" and not res.get("reward_json_present", False)
           and s["tests"] == N and len(set(names)) == N and s["failed"] == 0)
same = len(outcomes) == 5 and len(set(outcomes.values())) == 1 and len(set(shas.values())) == 1
say(f"identical rewards, CTRF outcomes and diagnostics.json in all five runs: {same}")
ok &= same
if not runs:
    (OUT / "alternatives_and_runs.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    sys.exit(1)

ref = runs[min(runs)]
truth_path = TASK / "tests" / "data" / "ground_truth.json"
truth = json.loads(truth_path.read_text(encoding="utf-8"))
ok &= table(f"reference, live (run {min(runs)}; every run identical: {same})", ref)

ctl_path = EVID / "control_results.json"
ctl = json.loads(ctl_path.read_text(encoding="utf-8")) if ctl_path.exists() else {}
say("\n== correct alternatives, run live from their original files (dev/task-393445/alt)")
for name in ("independent", "exact_variant"):
    p = OUT / "controls" / name / "diagnostics.json"
    r = ctl.get(name, {})
    say(f"\n{name}: reward {r.get('reward', '?')}, {r.get('n_passed', '?')} passed / {r.get('n_failed', '?')} failed, "
        f"{r.get('seconds', '?')} s, CTRF records {r.get('ctrf_records', '?')} ({r.get('ctrf_records_unique', '?')} "
        f"distinct), docker exit {r.get('docker_exit', '?')}")
    if not p.exists():
        say(f"  no diagnostics.json ({p})"); ok = False; continue
    alt = json.loads(p.read_text(encoding="utf-8"))
    ok &= table(f"{name}, live", alt) and r.get("reward") == "1"
    say(f"  distance from the reference ({COLS.replace(' error', ' difference')}; variance relative to the true value)")
    W = [0.0] * 4
    for k in sorted(alt):
        if alt[k].get("contract") != "ok" or ref[k].get("contract") != "ok":
            continue
        row = dist(parts(alt[k]["output"]), parts(ref[k]["output"]), truth[k]["salience_variance"])
        W = [max(w, x) for w, x in zip(W, row)]
        say(f"    {k}: {fmt(row)}")
    say(f"    largest: {fmt(W)}")

ans_path = EVID / "oracle_answers.json"
if ans_path.exists():
    local = json.loads(ans_path.read_text(encoding="utf-8"))
    say("\n== reference in the verifier image vs the stored fit of the same code outside the image (oracle_answers.json)")
    W = [0.0] * 4
    for k in sorted(ref):
        calls = TASK / "tests" / "data" / k / "hidden_calls.csv"
        rec = local.get(hashlib.sha256(calls.read_bytes()).hexdigest()) if calls.exists() else None
        if rec is None or ref[k].get("contract") != "ok":
            say(f"    {k}: no stored fit / no valid output"); continue
        row = dist(parts(ref[k]["output"]), parts(rec), truth[k]["salience_variance"])
        W = [max(w, x) for w, x in zip(W, row)]
        say(f"    {k}: {fmt(row)}")
    say(f"    largest: {fmt(W)}")

if ctl:
    say("\n== controls (control_results.json)")
    bad = 0
    for name, r in ctl.items():
        good = r.get("as_expected") and r.get("ctrf_records") == r.get("ctrf_records_unique")
        bad += not good
        say(f"{name:18s} expected {r.get('expected_reward')} reward {r.get('reward')}  failed {r.get('n_failed')} of "
            f"{r.get('n_failed', 0) + r.get('n_passed', 0)}  records {r.get('ctrf_records')}  reward.json "
            f"{r.get('reward_json_present')}  {r.get('seconds')} s  {'ok' if good else 'NOT AS EXPECTED'}")
    say(f"controls not as expected: {bad}")
    ok &= bad == 0
say(f"\nOVERALL: {'OK' if ok else 'DIFFERENCES FOUND'}")
(OUT / "alternatives_and_runs.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
sys.exit(0 if ok else 1)
