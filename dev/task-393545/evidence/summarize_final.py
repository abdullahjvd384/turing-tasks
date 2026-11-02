"""Assemble solution/evidence/validation.txt from logs/final: offline oracle run, five verifier runs on the identical
oracle artifact (rewards, test outcomes, diagnostics.json compared byte for byte), reward fault probes, regeneration
and isolation checks. usage: python summarize_final.py"""
import hashlib
import json
from pathlib import Path

L = Path(__file__).resolve().parents[4] / "dev" / "task-393545" / "evidence" / "logs" / "final"  # development layout
OUT = Path(__file__).resolve().parent / "validation.txt"
lines = ["Final-version validation of #393545 in the real images (dev/task-393545/evidence/final_validation.sh).", ""]
lines += ["== offline oracle run (agent image, docker run --network none, solve.sh; the agent image does not contain tests/)"] + (L / "offline_oracle.log").read_text().splitlines()
lines += ["", "== five verifier runs on the identical oracle artifact"] + (L / "determinism.log").read_text().splitlines()
digests, outcomes = [], []
for r in range(1, 6):
    d = L / f"det_{r}"
    diag = (d / "diagnostics.json").read_bytes()
    digests.append(hashlib.sha256(diag).hexdigest())
    out = (d / "pytest_stdout.txt").read_text().splitlines()
    outcomes.append(tuple(sorted(l for l in out if l.startswith(("PASSED ", "FAILED ", "ERROR ")))))
lines.append("diagnostics.json sha256 per run: " + " ".join(x[:16] for x in digests))
lines.append("diagnostics.json identical in all five runs: %s" % (len(set(digests)) == 1))
lines.append("pytest outcomes identical in all five runs: %s (%d checks, %d passed in run 1)"
             % (len(set(outcomes)) == 1, len(outcomes[0]), sum(l.startswith("PASSED ") for l in outcomes[0])))
diag = json.loads((L / "det_1" / "diagnostics.json").read_text())
import re
_src = (Path(__file__).resolve().parents[2] / "tests" / "test_state.py").read_text()
TOLS = [re.search(rf"^{k} = ([0-9.]+)", _src, re.M).group(1) for k in ("TOL_A", "TOL_RHO", "TOL_F")]
lines.append("per-dataset absolute errors (run 1; tolerances %s / %s / %s):" % tuple(TOLS))
for ds, rec in sorted(diag.items()):
    e = rec.get("abs_error", {})
    lines.append(f"  {ds}: max|dA| {e.get('coupling_matrix_max', float('nan')):.4f}  |d rho| "
                 f"{e.get('spectral_radius', float('nan')):.4f}  max|df| {e.get('evoked_fraction_max', float('nan')):.4f}")
lines += ["", "== reward fault probes (protected zero)"] + (L / "fault_probes.log").read_text().splitlines()
lines += ["", "== regeneration inside the verifier image"] + (L / "regeneration.log").read_text().splitlines()
lines += ["", "== reference runtime alone (largest hidden files)"] + ((L / "timing.log").read_text().splitlines() if (L / "timing.log").exists() else [])
lines += ["", "== exit-path isolation check"] + (L / "isolation_check.log").read_text().splitlines()
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("\n".join(lines[:40]))
# no personal paths in the shipped record
import re as _re
_t = OUT.read_text(encoding="utf-8")
_t = _re.sub(r"/mnt/c/Users/[^/]+/OneDrive/Desktop/Turing-tasks", "$REPO", _t)
_t = _re.sub(r"/home/[^/\s]+", "~", _t)
OUT.write_text(_t, encoding="utf-8", newline=chr(10))
