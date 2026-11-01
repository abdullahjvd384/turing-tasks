"""Assemble solution/evidence/validation.txt from logs/final: offline oracle run, five verifier runs on the identical
oracle artifact (rewards, test outcomes, diagnostics.json compared byte for byte), reward fault probes, regeneration
and isolation checks. usage: python summarize_final.py"""
import hashlib
import json
from pathlib import Path

L = Path(__file__).resolve().parent / "logs" / "final"
OUT = Path(__file__).resolve().parents[3] / "tasks" / "task-404444" / "solution" / "evidence" / "validation.txt"
lines = ["Final-version validation of #404444 in the real images (dev/task-404444/evidence/final_validation.sh).", ""]
lines += ["== offline oracle run (agent image, docker run --network none, solve.sh)"] + (L / "offline_oracle.log").read_text().splitlines()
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
lines.append("per-dataset absolute errors (run 1; tolerances 0.035 / 0.025 / 0.030):")
for ds, rec in sorted(diag.items()):
    e = rec.get("abs_error", {})
    lines.append(f"  {ds}: max|dA| {e.get('response_matrix_max', float('nan')):.4f}  |drho| "
                 f"{e.get('spectral_radius', float('nan')):.4f}  max|df| {e.get('response_fraction_max', float('nan')):.4f}")
lines += ["", "== reward fault probes (protected zero)"] + (L / "fault_probes.log").read_text().splitlines()
lines += ["", "== regeneration inside the verifier image"] + (L / "regeneration.log").read_text().splitlines()
lines += ["", "== exit-path and resource-limit isolation check (re-run alone on an idle Docker VM; the first run inside stream B, with the VM saturated by two determinism runs, did not see the cpu_widen probe exceed 2 CPUs because it never obtained them)"] + (L / "isolation_check.log").read_text().splitlines()
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("\n".join(lines[:40]))
