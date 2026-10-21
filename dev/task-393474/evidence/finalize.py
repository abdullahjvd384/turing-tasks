"""Fill the README / runs.md placeholders from the control results, then ship the evidence."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(".")
EV = ROOT / "dev/task-393474/evidence"
README = ROOT / "tasks/task-393474/README.md"
PY = sys.executable

table = subprocess.run([PY, str(EV / "merge_controls.py")], capture_output=True, text=True, check=True).stdout
print(table)
assert "all controls as expected, no reward.json left" in table, "controls not as expected"
table_md = table.split("\nall controls")[0].strip()
res = json.loads((EV / "control_results.json").read_text())
nf = {k: v["n_failed"] for k, v in res.items()}
secs = res["oracle"]["seconds"]
HARBOR = os.environ["HARBOR_TIME"]  # e.g. "14 min 2 s", from logs/harbor.log

controls = f"""**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

{table_md}

Every control is as expected and none left a `reward.json`. The independent comparator passes all 27 checks
with a model of the level that the reference does not use, so the tolerances admit correct methods other
than the reference. Every control that skips a crux fails on the real hidden sets: ignored sampling fails
{nf['ignore_sampling']} checks, rescaled sampling {nf['rescale_sampling']}, one level per night
{nf['session_level']}, the two together {nf['rescale_session']}, and the smoother {nf['smoother_1min']} and
{nf['smoother_1p5min']} at its two widths.

**Runs** (2026-10-20/21, the verifier as uploaded). The controls were graded from WSL on a 4-thread laptop.
In a first pass, another task's verifier ran on the same machine and pushed the reference, comparator and
one-level-per-night runs past the 600-s limit; those three were re-graded (two at a time, while a Harbor run
was going on, so the machine was still fully loaded). The reference then took {secs:.0f} s for all six hidden
sets ({secs / 6:.0f} s per set on average, against the 600-s limit per run). Every crux control fails through
its accuracy checks, none through a timeout. Other checks:
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live
  runner process, file or IPC object was left, and output was used only on exit 0
  (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).
- **Determinism**: two runs of the reference on the same data give byte-identical output.

**Harbor** (local Docker, final code): oracle reward 1.0 with no exception ({HARBOR} including
`solve.sh` on the three development datasets); nop agent reward 0.0.
"""
s = README.read_text(encoding="utf-8")
assert "CONTROLS_AND_RUNS" in s
s = s.replace("CONTROLS_AND_RUNS\n", controls)
s = s.replace("`|ΔA_ij| ≤ TOL_A`", "`|ΔA_ij| ≤ 0.13`").replace("`|Δρ| ≤ TOL_RHO`", "`|Δρ| ≤ 0.11`").replace("`|Δf_i| ≤ TOL_F`", "`|Δf_i| ≤ 0.14`")
README.write_text(s, encoding="utf-8", newline="\n")

r = (EV / "runs.md").read_text(encoding="utf-8")
r = r.replace("CONTROLS_SUMMARY", f"all 26 as expected, no reward.json left (README table); every crux control fails through accuracy checks, none through a timeout. First pass in four parallel streams; the reference, comparator and one-level-per-night controls hit the 600-s limit there because another task's verifier ran on the same machine (invalid runs, discarded) and were re-graded two at a time next to a Harbor run: the reference took {secs:.0f} s for all six hidden sets ({secs / 6:.0f} s per set on average, limit 600 s per run).")
r = r.replace("HARBOR_SUMMARY", f"oracle reward 1.0, 0 exceptions ({HARBOR} including solve.sh on the three development datasets; final code and tolerances); nop reward 0.0.")
(EV / "runs.md").write_text(r, encoding="utf-8", newline="\n")
for f in (README, EV / "runs.md"):
    t = f.read_text(encoding="utf-8")
    for ph in ("CONTROLS_AND_RUNS", "CONTROLS_SUMMARY", "HARBOR_SUMMARY", "TOL_A`", "TOL_F`", "TOL_RHO`"):
        assert ph not in t, (f, ph)
subprocess.run([PY, str(EV / "ship_evidence.py")], check=True)
print("finalized")
