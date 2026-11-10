"""Assemble solution/evidence/validation.txt from logs/final (v1.2.0): offline oracle run, five verifier runs on the
identical oracle artifact (rewards, CTRF records, test outcomes, diagnostics.json compared byte for byte), the correct
alternatives run live, the reward fault probes, regeneration and isolation checks. usage: python summarize_final.py"""
import hashlib
import json
from pathlib import Path

EV = Path(__file__).resolve().parent
L = EV / "logs" / "final"
OUT = EV.parents[2] / "tasks" / "task-404444" / "solution" / "evidence" / "validation.txt"
lines = ["Final-version validation of #404444 v1.2.0 in the real images (dev/task-404444/evidence/final_validation.sh;",
         "streams A and B side by side, each one verifier at a time; the isolation check alone afterwards).", ""]
lines += ["== offline oracle run (agent image, docker run --network none, solve.sh)"] + (L / "offline_oracle.log").read_text().splitlines()
lines += ["", "== five verifier runs on the identical oracle artifact"] + (L / "determinism.log").read_text().splitlines()
digests, outcomes, ctrfs = [], [], []
for r in range(1, 6):
    d = L / f"det_{r}"
    digests.append(hashlib.sha256((d / "diagnostics.json").read_bytes()).hexdigest())
    out = (d / "pytest_stdout.txt").read_text().splitlines()
    outcomes.append(tuple(sorted(l for l in out if l.startswith(("PASSED ", "FAILED ", "ERROR ")))))
    tests = json.loads((d / "ctrf.json").read_text())["results"]["tests"]
    ctrfs.append((len(tests), len({t["name"] for t in tests}), sum(int(t.get("retries", 0) or 0) for t in tests),
                  tuple(sorted((t["name"], t["status"]) for t in tests))))
lines.append("diagnostics.json sha256 per run: " + " ".join(x[:16] for x in digests))
lines.append("diagnostics.json identical in all five runs: %s" % (len(set(digests)) == 1))
lines.append("pytest outcomes identical in all five runs: %s (%d checks, %d passed in run 1)"
             % (len(set(outcomes)) == 1, len(outcomes[0]), sum(l.startswith("PASSED ") for l in outcomes[0])))
lines.append("ctrf.json per run (records / distinct names / retries): "
             + " ".join(f"{n}/{u}/{rt}" for n, u, rt, _ in ctrfs)
             + "; records identical in all five runs: %s" % (len({c[3] for c in ctrfs}) == 1))
lines.append("ctrf.json record names (run 1): " + ", ".join(n for n, _ in ctrfs[0][3]))
diag = json.loads((L / "det_1" / "diagnostics.json").read_text())
lines.append("per-dataset absolute errors (run 1; tolerances 0.035 / 0.025 / 0.030):")
for ds, rec in sorted(diag.items()):
    e = rec.get("abs_error", {})
    lines.append(f"  {ds}: max|dA| {e.get('response_matrix_max', float('nan')):.4f}  |drho| "
                 f"{e.get('spectral_radius', float('nan')):.4f}  max|df| {e.get('response_fraction_max', float('nan')):.4f}")

ctl = json.loads((EV / "control_results.json").read_text())
ctl.update(json.loads((EV / "control_results_A.json").read_text()))
lines += ["", "== correct alternatives, run LIVE from their original files in the real verifier (never replayed)",
          "   per-run seconds: observed from outside the container (docker top every 5 s), at most 5 s below the true time;",
          "   the verifier itself refuses any run that reaches 600 s"]
for name in ("independent", "ar_level", "exact_variant"):
    r = ctl[name]
    lines.append(f"{name}: reward {r['reward']}, {r['n_failed']} of {r['n_failed'] + r['n_passed']} checks failed, "
                 f"ctrf {r['ctrf_records']} records / {r['ctrf_unique_names']} names / {r['ctrf_retries']} retries, "
                 f"verifier session {r['seconds']} s, estimator runs {r['run_seconds_observed']} s")
    for ds, e in sorted(r["abs_errors_A_rho_f"].items()):
        lines.append(f"  {ds}: max|dA| {e[0]:.4f}  |drho| {e[1]:.4f}  max|df| {e[2]:.4f}")
lines += ["", "== every control (control_results.json + control_results_A.json)"]
for name, r in ctl.items():
    lines.append(f"{name:18s} reward {r['reward']} expected {r['expected_reward']} as_expected {r['as_expected']} "
                 f"failed {r['n_failed']}/{r['n_failed'] + r['n_passed']} ctrf {r['ctrf_records']}/{r['ctrf_unique_names']} "
                 f"{r['seconds']} s")
lines += ["", "== reward fault probes (protected zero, published by atomic replacement)"] + (L / "fault_probes.log").read_text().splitlines()
lines += ["", "== regeneration inside the verifier image"] + (L / "regeneration.log").read_text().splitlines()
lines += ["", "== exit-path and resource-limit isolation check (alone on an idle Docker VM, after streams A and B)",
          "   zombies: runner processes already killed and exited, not reaped because the check itself runs as PID 1 of",
          "   a container without an init process; they hold no CPU, memory, files or IPC (counted apart from live ones)"] + (L / "isolation_check.log").read_text().splitlines()
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("\n".join(lines[:60]))
