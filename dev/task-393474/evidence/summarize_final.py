"""Assemble solution/evidence/validation.txt from logs/final: offline oracle run, five verifier runs on the identical
oracle artifact (rewards, test outcomes, diagnostics.json compared byte for byte), reward fault probes, regeneration
and isolation checks. usage: python summarize_final.py"""
import hashlib
import json
from pathlib import Path

L = Path(__file__).resolve().parent / "logs" / "final"
OUT = Path(__file__).resolve().parents[3] / "tasks" / "task-393474" / "solution" / "evidence" / "validation.txt"
lines = ["Final-version validation of #393474 in the real images (dev/task-393474/evidence/final_validation.sh).", ""]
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
tol = json.loads((Path(__file__).resolve().parent / "tolerances.json").read_text())
lines.append(f"per-dataset errors (run 1; tolerances {tol['A']} / {tol['rho']} / {tol['f']} absolute, {tol['V']} relative):")
for ds, rec in sorted(diag.items()):
    e = rec.get("abs_error", {})
    lines.append(f"  {ds}: max|dA| {e.get('response_matrix_max', float('nan')):.4f}  |drho| "
                 f"{e.get('spectral_radius', float('nan')):.4f}  max|df| {e.get('response_fraction_max', float('nan')):.4f}  "
                 f"|dV|/V {e.get('salience_variance_rel', float('nan')):.4f}")
lines += ["", "== reward fault probes (protected zero)"] + (L / "fault_probes.log").read_text().splitlines()
lines += ["", "== regeneration inside the verifier image"] + (L / "regeneration.log").read_text().splitlines()
lines += ["", "== exit-path isolation check"] + (L / "isolation_check.log").read_text().splitlines()
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("\n".join(lines[:40]))

# ---- machine-readable summary and the README paragraph (read by fill_readme.py)
import re
off = (L / "offline_oracle.log").read_text()
m = re.search(r"offline oracle: exit (\d+), (\d+) s", off)
detlog = (L / "determinism.log").read_text().splitlines()
runs = [re.search(r"determinism run (\d): docker exit (\d+), (\d+) s, reward (\d+)", l) for l in detlog]
runs = sorted({int(x.group(1)): x for x in runs if x}.items())
rewards = [x.group(4) for _, x in runs]
secs = [int(x.group(3)) for _, x in runs]
n_pass = sum(l.startswith("PASSED ") for l in outcomes[0]); n_fail = len(outcomes[0]) - n_pass
json.dump({"reward": rewards[0] if len(set(rewards)) == 1 else "mixed", "n_passed": n_pass, "n_failed": n_fail,
           "run_secs": secs, "oracle_secs": int(m.group(2))},
          open(Path(__file__).resolve().parent / "determinism_summary.json", "w"))
errs = {k: max(rec.get("abs_error", {}).get(k, float("nan")) for rec in diag.values())
        for k in ("response_matrix_max", "spectral_radius", "response_fraction_max", "salience_variance_rel")}
fp = (L / "fault_probes.log").read_text()
iso = (L / "isolation_check.log").read_text()
reg = (L / "regeneration.log").read_text()
para = (f"Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, "
        f"which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development "
        f"datasets: exit {m.group(1)}, {m.group(2)} s (with other fits sharing the laptop's two physical cores). "
        f"{len(runs)} verifier runs on that identical oracle artifact: reward {rewards[0]} each ({n_pass} of {n_pass + n_fail} "
        f"tests), {min(secs)} to {max(secs)} s per run of six datasets (up to three runs at once), identical pytest outcomes "
        f"in all runs: {len(set(outcomes)) == 1}, byte-identical `diagnostics.json`: {len(set(digests)) == 1} (fixed seed). "
        f"Its errors on the hidden files: at most {errs['response_matrix_max']:.3f} (matrix entry), "
        f"{errs['spectral_radius']:.3f} (spectral radius), {errs['response_fraction_max']:.3f} (fraction), "
        f"{100 * errs['salience_variance_rel']:.1f} % (variance, relative). Reward fault probes: a test module that fails "
        f"to import, the test-session backstop (shortened to 20 s for the probe), SIGTERM and SIGKILL of the verifier during "
        f"the first estimator run leave `reward.txt = 0` ({fp.count('reward.txt = 0')} of 4 probes). The exit-path "
        f"isolation check passes on every path: {'ALL PASS' in iso}. Regeneration in the verifier image: hidden files and "
        f"`ground_truth.json` identical: {'hidden files and ground_truth.json: identical' in reg}; development files "
        f"identical: {'development files: identical' in reg}.")
(Path(__file__).resolve().parent / "validation_paragraph.txt").write_text(para + "\n")
print(para)
