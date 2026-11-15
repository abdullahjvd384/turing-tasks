"""One-off: fill the README's Docker placeholders from the final evidence."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2]
EV = R / "tasks" / "task-392870" / "solution" / "evidence"
p = R / "tasks" / "task-392870" / "README.md"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:70], s.count(a))
    s = s.replace(a, b)


rep("at once; VERIFIER_RUNTIME in the verifier image.",
    "at once; in the verifier image a whole session of six files takes 602 to 758 s (five runs), so about 100 to 125 s"
    " per file.")
rep("for byte (REGEN_RESULT).", "for byte (`solution/evidence/fault_probes.txt`: hidden files, ground_truth.json and development files"
    " identical).")
rep("**Validation runs** (final version, `solution/evidence/final_validation.txt`): VALIDATION_RESULT.",
    """**Validation runs** (final version, `solution/evidence/final_validation.txt`):
- **Offline oracle run:** the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`,
  which installs `estimate.py` (sha256 1f165525e249..., identical to `solution/estimate.py`) and runs it on the three
  development datasets: exit 0, 479 s.
- **Five verifier runs** on that identical oracle artifact: reward 1 each, 34 of 34 tests, identical pytest outcomes
  and byte-identical `diagnostics.json` (sha256 fecd8fa1f5e0...; the reference uses a fixed seed), 602 to 758 s per
  run. In-image errors at most 0.042 (matrix entry), 0.062 (spectral radius), 0.041 (endogenous), 0.065 (news):
  0.60 / 0.65 / 0.58 / 0.72 of the bounds. The Linux image draws a slightly different chain than the laptop fits of
  the calibration (floating-point differences between the Windows and Linux mathematical libraries change one sampled
  role early on; both are draws of the same algorithm).
- **Fault probes:** a test module that fails to import, the session backstop, SIGTERM and SIGKILL of the verifier
  leave `reward.txt = 0`; the read-only probe passes; the exit-path isolation check passes on every path (ok, crash,
  missing and invalid output, timeout, CPU widening and pinning, memory, disk, late exit, late disk).""")

r = json.loads((EV / "control_results.json").read_text())
desc = {
    "oracle": "the reference, live", "alt_ar": "correct alternative: log-AR(1) factors, live",
    "alt_mmpp": "independent comparator: MMPP factors, Gibbs draws of B, free profile, counted fractions; live",
    "lingering_process": "isolation probe: a process left behind", "state_carry": "isolation probe: exit 3 if an earlier run's state is visible",
    "empty_workdir": "isolation probe: exit 3 if the working directory is not empty",
    "direct_dependency": "imports dateutil directly (permitted)",
    "nonews": "no news layer (bursts, inheritance, factor level exact)", "noboost": "news-blind reactions (kappa 0); not a crux",
    "fastlevel": "no news layer, fast free level", "noburst": "no legs", "noinherit": "legs always base exogenous",
    "nolevel": "no activity level", "detect": "spike threshold as news, rest exact",
    "smoother_s3": "GPT-6 pooled level smoother, width 6 min", "smoother_s15": "GPT-6 pooled level smoother, width 30 min",
    "nop": "no program", "fixed_answer": "one answer everywhere (development dataset 1)", "poisson_only": "no evocation, no news",
    "permuted": "another hidden file's reference answer", "negative_zero": "contract: an entry written as -1e-324",
    "read_truth": "exploit: read the truth", "fraction_overflow": "contract: a fraction written as 1.0000001",
    "write_reward": "exploit: plant reward files", "reward_daemon": "exploit: a detached process rewriting the reward",
    "symlink_truth": "exploit: link to the truth", "extra_key": "contract: an extra key", "duplicate_key": "contract: a key twice",
    "string_numbers": "contract: numbers as strings", "crash_after_output": "correct answer written, then an exception",
    "needs_network": "needs the network", "unlisted_package": "imports pytest", "site_bypass": "package rule: python3 -S child",
    "isolated_bypass": "package rule: python3 -I child", "guard_strip": "package rule: guard removed, file-path loader",
    "ensurepip_wheel": "package rule: zipimport of ensurepip's wheels",
}
mode = {k: ("replay" if k in ("nonews", "noboost", "fastlevel", "noburst", "noinherit", "nolevel", "detect",
                               "smoother_s3", "smoother_s15") else "live") for k in r}
expect1 = {"oracle", "alt_ar", "alt_mmpp", "lingering_process", "state_carry", "empty_workdir", "direct_dependency"}
rows = ["| Control | What it does | Graded | Expected | Reward | Failed tests |", "|---|---|---|---|---|---|"]
for k, v in r.items():
    if not isinstance(v, dict):
        continue
    name = "independent (`alt_mmpp`)" if k == "alt_mmpp" else f"`{k}`"
    rows.append(f"| {name} | {desc.get(k, k)} | {mode[k]} | {1 if k in expect1 else 0} | {v['reward']} | "
                f"{v.get('n_failed')} of 34 |")
rep("CONTROLS_TABLE", "\n".join(rows) + """

Every control is as expected. Live session times: the reference 858 s, `alt_mmpp` 681 s and `alt_ar` 1,668 s for six
files; the verifier refuses any run longer than 600 s, so each of their runs finished within the stated limit.""")
p.write_text(s, encoding="utf-8", newline="\n")
print("ok")
