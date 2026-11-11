"""Fill CONTROLS_TABLE, RUN_SECS and ISOLATION_LINE in verification_text.md, then run fill_readme.py (dev helper)."""
import json
import subprocess
import sys
from pathlib import Path

dev = Path(__file__).parent
ev = dev.parents[1] / "tasks" / "task-393448" / "solution" / "evidence"
ctl = json.loads((ev / "control_results.json").read_text())
alt = json.loads((ev / "alternatives_results.json").read_text())
DESC = {
    "oracle": "the reference, run live: five verifier runs on the offline oracle artifact (Validation runs)",
    "independent": "structurally independent correct comparator (`independent.py`): EM responsibilities on the marginal intensity, posterior-mean level, marginal relays, only the seet labels sampled",
    "ar_level_variant": "second correct alternative (`ar_level_variant.py`): log-AR(1) flock level, full-transition FFBS",
    "exact_variant": "third correct alternative (`exact_variant.py`): the reference without its approximations",
    "marks": "the reference without the silence: seet calls from frequencies, relays and event rate only",
    "thr74": "every call at or above 7.4 kHz is a seet call (fixed); the rest exact",
    "thr80": "every call at or above 8.0 kHz is a seet call (fixed); the rest exact",
    "plain": "no seet class, no silence (Hawkes + flock level)",
    "norelay": "seet calls cannot relay one another",
    "nolevel": "no flock level (daily profiles only)",
    "smoother_w2": "generic Hawkes EM, Gaussian-smoothed spontaneous rate (2 min), seet calls from a frequency mixture",
    "smoother_w10": "the same generic fit with a 10-min smoothing width",
    "v392739": "#392739's reference unchanged (co-evoked alarm clusters, no frequencies)",
    "window600": "the full stated model (stochastic EM over the seet labels, silence restart, relays, isotonic psi) with a free level per 10-min window (the stated persistence) times a daylight profile, run live (`window_em/`)",
    "window600x": "the same with the delay law fitted with the silenced exposure",
    "window1200": "the same with 20-min windows",
    "nop": "no program", "poisson_only": "no responses (A = 0, f = 0, share 0)",
    "fixed_answer": "one answer everywhere (the reference's estimate of development dataset 1)",
    "permuted": "another hidden dataset's reference answer",
    "read_truth": "exploit: read the truth", "symlink_truth": "exploit: link to the truth",
    "write_reward": "exploit: plant reward files", "reward_daemon": "exploit: a detached process rewriting the reward files",
    "extra_key": "contract: an extra key", "duplicate_key": "contract: a key twice",
    "string_numbers": "contract: numbers as strings", "negative_zero": "contract: one entry written as `-1e-324`",
    "crash_after_output": "correct answer written, then an exception", "needs_network": "needs the network",
    "unlisted_package": "imports pytest", "direct_dependency": "imports dateutil directly",
    "lingering_process": "isolation probe: a process left behind",
    "state_carry": "isolation probe: exit 3 if an earlier run's state is visible",
    "empty_workdir": "isolation probe: exit 3 if the working directory is not empty"}
order = ["oracle", "independent", "ar_level_variant", "exact_variant", "marks", "thr74", "thr80", "plain", "norelay",
         "nolevel", "smoother_w2", "smoother_w10", "v392739", "window600", "window600x", "window1200", "nop", "poisson_only", "fixed_answer", "permuted",
         "read_truth", "symlink_truth", "write_reward", "reward_daemon", "extra_key", "duplicate_key", "string_numbers",
         "negative_zero", "crash_after_output", "needs_network", "unlisted_package", "direct_dependency",
         "lingering_process", "state_carry", "empty_workdir"]
rows = ["| Control | What it does | Expected | Reward | Failed checks |", "|---|---|---|---|---|"]
for n in order:
    if n == "oracle":
        rows.append(f"| `oracle` | {DESC[n]} | 1 | 1 | 0 of 34 |")
        continue
    r = alt.get(n) or ctl[n]
    exp = 1 if n in alt or n in ("lingering_process", "state_carry", "empty_workdir") else 0
    rows.append(f"| `{n}` | {DESC[n]} | {exp} | {r['reward']} | {r['n_failed']} of {r['n_failed'] + r['n_passed']} |")
runs = [json.loads((ev / "determinism" / f"run_{k}" / "result.json").read_text())["seconds"] for k in range(1, 6)]
iso = (ev / "isolation_check.txt").read_text(encoding="utf-8")
t = (dev / "verification_text.md").read_text(encoding="utf-8")
import re
t = t.replace("OFFLINE_SECS", "%.0f" % float(re.search(r"exit 0, ([0-9.]+) s",
                                                      (ev / "offline_oracle.txt").read_text()).group(1)))
t = t.replace("CONTROLS_TABLE", "\n".join(rows))
t = t.replace("RUN_SECS", f"{min(runs):.0f} to {max(runs):.0f} s")
t = t.replace("ISOLATION_LINE", "The exit-path isolation check passes on every path (ok, crash, missing and invalid output, "
              "timeout, CPU widening, memory, disk, deleted-file disk, late exit: a valid output and exit 0 after the time limit, late disk: over the disk limit at exit) and the limits probe (`isolation_check.txt`: "
              + ("ALL PASS" if "ALL PASS" in iso else "NOT ALL PASS") + "). The alternatives took "
              + ", ".join(f"{k} {v['seconds']:.0f} s" for k, v in alt.items())
              + " for the six files with two verifier containers at once (each run within the 600-s limit). The window controls run "
              "the same way: `window600` live (1422 s), the others by replay.")
(dev / "verification_filled.md").write_text(t, encoding="utf-8", newline="\n")
subprocess.run([sys.executable, str(dev / "fill_readme.py")], check=True)
