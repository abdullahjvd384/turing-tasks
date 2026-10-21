"""Summarise the profile scan (logs/profile_scored_*.jsonl) into solution/evidence/profile_scored.txt and copy
profile_scored.py next to it. The verdict line is 'ALL FILES PASS' only if, for every hidden file and every
scored quantity, each attainable boundary (truth +- tolerance) is at least THRESHOLD log-likelihood units worse
than the free fit and every fit converged.

usage: python summarize_profile.py <task_dir>
"""
import json
import shutil
import sys
from pathlib import Path

TASK = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
THRESHOLD = 3.0

rows = []
for f in sorted((HERE / "logs").glob("profile_scored_*.jsonl")):
    rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
free = {r["dataset"]: r for r in rows if r["kind"] == "free"}
pins = [r for r in rows if r["kind"] == "pin"]
expected = {(ds, f"{q}[{j}]", s) for ds in truth for q in ("cascade_size", "load_reduction") for j in range(3)
            for s in (-1, 1)}
have = {(r["dataset"], r["quantity"], r["side"]) for r in pins}
missing = sorted(expected - have)

out = ["# Profile likelihood of the scored quantities on the hidden files (task 392762)", "",
       "Script: profile_scored.py (shipped next to this file; run as python profile_scored.py <task_dir> <out.jsonl>).",
       "For each hidden file the reference model (solution/estimate.py) is fitted freely, then refitted with one scored",
       "quantity pinned at truth - tolerance and at truth + tolerance (TOL_K = 0.50, TOL_R = 0.10, read from",
       "tests/test_state.py), everything else maximised. delta = loglik(free) - loglik(pinned). A file determines a",
       f"quantity within its tolerance if both boundaries have delta >= {THRESHOLD} (2-df 95% threshold; 1-df is 1.92).",
       "'unattainable' = the boundary lies outside the quantity's range (cascade size < 0, load reduction outside",
       "[0, 1]), so no admissible fit exists there. 'last' = gain of one more plain ECM step after convergence.", ""]
ok = not missing
for ds in sorted(truth):
    fr = free.get(ds)
    if fr is None:
        ok = False
        out.append(f"{ds}: free fit missing"); continue
    ok &= fr["converged"]
    out.append(f"{ds}: free loglik {fr['ll']:.2f} ({fr['iters']} ECM maps, converged {fr['converged']}, last {fr['last_step']:+.4f})")
    out.append(f"  free estimates: cascade_size {[round(x, 3) for x in fr['cascade_size']]}, "
               f"load_reduction {[round(x, 3) for x in fr['load_reduction']]}")
    out.append(f"  truth:          cascade_size {[round(x, 3) for x in truth[ds]['cascade_size']]}, "
               f"load_reduction {[round(x, 3) for x in truth[ds]['load_reduction']]}")
    out.append(f"  {'quantity':18s} {'truth':>7s} {'target -':>9s} {'delta -':>8s} {'target +':>9s} {'delta +':>8s}  verdict")
    for q in ("cascade_size", "load_reduction"):
        for j in range(3):
            name = f"{q}[{j}]"
            cell, verdict = {}, "pass"
            for s in (-1, 1):
                r = next((x for x in pins if x["dataset"] == ds and x["quantity"] == name and x["side"] == s), None)
                if r is None:
                    cell[s] = ("-", "missing"); verdict = "MISSING"; ok = False; continue
                if r["status"] == "unattainable":
                    cell[s] = (f"{r['target']:.3f}", "unattain."); continue
                cell[s] = (f"{r['target']:.3f}", f"{r['delta_ll']:.2f}")
                if r["delta_ll"] < THRESHOLD or not r.get("converged", False):
                    verdict = "FAIL" if r["delta_ll"] < THRESHOLD else "NOT CONVERGED"; ok = False
            out.append(f"  {name:18s} {truth[ds][q][j]:7.3f} {cell[-1][0]:>9s} {cell[-1][1]:>8s} "
                       f"{cell[1][0]:>9s} {cell[1][1]:>8s}  {verdict}")
    out.append("")
attainable = [r["delta_ll"] for r in pins if r["status"] != "unattainable" and r["delta_ll"] is not None]
if attainable:
    out.append(f"Attainable boundaries: {len(attainable)}; smallest delta {min(attainable):.2f}; "
               f"median {sorted(attainable)[len(attainable) // 2]:.2f}.")
if missing:
    out.append(f"Missing boundary fits: {len(missing)}")
out.append("ALL FILES PASS" if ok else "NOT ALL FILES PASS")
dest = TASK / "solution" / "evidence"
(dest / "profile_scored.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
shutil.copy(HERE / "profile_scored.py", dest / "profile_scored.py")
print("\n".join(out))
