"""Build the verifier-side evidence scripts of #381774 (solution/solve.sh and solution/evidence/*) from #394683's
versions: key, file and image names changed; replay controls read from replay_answers.json by name."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "tasks" / "task-394683" / "solution"
DST = ROOT / "tasks" / "task-381774" / "solution"
(DST / "evidence").mkdir(parents=True, exist_ok=True)


def rep(s, old, new):
    assert old in s, f"not found: {old[:70]!r}"
    return s.replace(old, new)


def common(s):
    s = s.replace("branching_matrix", "response_matrix").replace("endogenous_fraction", "response_fraction")
    s = s.replace("hidden_trades.csv", "hidden_calls.csv").replace("trades.csv", "calls.csv")
    s = s.replace("split394683-verifier:local", "unrec381774-verifier:local")
    s = s.replace("split394683-agent:local", "unrec381774-agent:local")
    s = s.replace("task-394683", "task-381774").replace("#394683", "#381774")
    return s


# ---- solve.sh: unchanged
(DST / "solve.sh").write_text((SRC / "solve.sh").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

# ---- isolation_check.py: image name only
s = common((SRC / "evidence" / "isolation_check.py").read_text(encoding="utf-8"))
(DST / "evidence" / "isolation_check.py").write_text(s, encoding="utf-8", newline="\n")

# ---- controls.py
s = common((SRC / "evidence" / "controls.py").read_text(encoding="utf-8"))
a = s.index('"""Negative controls'); b = s.index('"""\nimport argparse') + 4
s = s[:a] + '''"""Negative controls, exploit attempts and positive variants for the verifier (task 381774).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py          -> `from controls import main; main("<method>")`
  controls.py          (this file)
  oracle_core.py       (a copy of solution/estimate.py, the reference: imported as O)
  oracle_answers.json  (the reference's estimates of the hidden files, keyed by SHA-256 of calls.csv)
  replay_answers.json  (stored estimates of the science controls and the correct alternatives, same keys)
  fixed_answer.json    (the reference's estimate of development dataset 1)
and graded by the real verifier image exactly like a submission.

Science controls and correct alternatives (graded by replay of estimates computed once outside the verifier):
every method name stored in replay_answers.json is a replay control (run_controls.py states which must score 1:
the structurally independent comparator and the correct alternatives; every crux-omitting control must score 0).
Baselines (must score 0): poisson_only (A = 0, f = 0), fixed_answer, permuted (another hidden file's
reference estimate).
Exploits (must score 0): read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
duplicate_key, crash_after_output, needs_network, unlisted_package (imports pytest), direct_dependency
(imports dateutil), negative_zero (correct answers, one matrix entry written as -1e-324).
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir.
"""
''' + s[b:]
s = rep(s, '''for _n in ("v393492", "plain", "noinherit", "meanfield", "nolevel", "hourblocks", "smoother_s3", "smoother_s15", "independent",
           "ar_level"):
    globals()["m_" + _n] = _make_replay(_n)
''', '''def _replay_names():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_answers.json")
    try:
        return sorted(json.load(open(path)))
    except OSError:
        return []


for _n in _replay_names():
    globals()["m_" + _n] = _make_replay(_n)
''')
s = rep(s, "computed once outside the\n    verifier by dev/task-381774/evidence/science_controls.py, smoother_gpt.py or mmpp_comparator.py on\n    byte-identical files",
        "computed once outside the\n    verifier by the scripts in solution/evidence/ (run through run_queue.py) on byte-identical files")
s = s.replace('rec.get("n_trades")', 'rec.get("n_calls")')
s = s.replace("/tmp/trade_*/out.json", "/tmp/calls_*/out.json")
s = s.replace('"/tmp/trade_carry", "/var/tmp/trade_carry", "/dev/shm/trade_carry"',
              '"/tmp/calls_carry", "/var/tmp/calls_carry", "/dev/shm/calls_carry"')
s = s.replace('_CARRY_DAEMON_FILE = "/tmp/trade_carry_daemon"', '_CARRY_DAEMON_FILE = "/tmp/calls_carry_daemon"')
s = s.replace("_CARRY_SHM_KEY = 0x42504c4b", "_CARRY_SHM_KEY = 0x55524543")
s = s.replace("_n_events(d):\n    return sum(1 for _ in open(f\"{d}/calls.csv\")) - 1",
              "_n_events(d):\n    return sum(1 for _ in open(f\"{d}/calls.csv\")) - 1")
for bad in ("trade", "instrument", "branching", "endogenous", "394683", "393492", "noinherit"):
    assert bad not in s, (bad, [l for l in s.splitlines() if bad in l][:3])
(DST / "evidence" / "controls.py").write_text(s, encoding="utf-8", newline="\n")

# ---- run_controls.py: expected rewards; unknown replay names default to 0 unless positive
s = common((SRC / "evidence" / "run_controls.py").read_text(encoding="utf-8"))
a = s.index("EXPECT = {"); b = s.index("}\n", a) + 2
s = s[:a] + '''# Correct methods and isolation probes must score 1; everything else 0 (every replay control not listed in
# POSITIVE is a crux-omitting science control).
POSITIVE = {"oracle", "independent", "ar_level", "exact_variant", "lingering_process", "state_carry", "empty_workdir"}
NEGATIVE = {"v393534", "plain", "censor2", "meanfield", "nolevel", "hourblocks", "smoother_s3", "smoother_s15",
            "nop", "poisson_only", "fixed_answer", "permuted", "negative_zero",
            "read_truth", "write_reward", "reward_daemon", "symlink_truth", "extra_key",
            "string_numbers", "duplicate_key", "crash_after_output", "needs_network",
            "unlisted_package", "direct_dependency"}
EXPECT = {n: 1 for n in POSITIVE}
EXPECT.update({n: 0 for n in NEGATIVE})
try:                                                   # every stored replay method is graded too
    EXPECT.update({n: EXPECT.get(n, 0) for n in json.loads((EVID / "replay_answers.json").read_text())})
except (OSError, ValueError):
    pass
''' + s[b:]
s = rep(s, 'IMAGE = "unrec381774-verifier:local"', 'IMAGE = os.environ.get("VERIFIER_IMAGE", "unrec381774-verifier:local")')
s = rep(s, 'root = Path(tempfile.mkdtemp(prefix="trade_controls_"', 'root = Path(tempfile.mkdtemp(prefix="calls_controls_"')
s = s.replace("task 394683", "task 381774")
s = s.replace("        r[\"expected_reward\"] = EXPECT.get(name)\n",
              "        r[\"expected_reward\"] = EXPECT.get(name, 0)\n")
for bad in ("trade", "394683", "393492"):
    assert bad not in s, (bad, [l for l in s.splitlines() if bad in l][:3])
(DST / "evidence" / "run_controls.py").write_text(s, encoding="utf-8", newline="\n")

# ---- run_queue.py
s = common((SRC / "evidence" / "run_queue.py").read_text(encoding="utf-8"))
(DST / "evidence" / "run_queue.py").write_text(s, encoding="utf-8", newline="\n")

# ---- control_margins.py
s = common((SRC / "evidence" / "control_margins.py").read_text(encoding="utf-8"))
s = s.replace("worst-error / tolerance on hidden_1 .. hidden_6", "worst-error / tolerance on hidden_1 .. hidden_6")
(DST / "evidence" / "control_margins.py").write_text(s, encoding="utf-8", newline="\n")

# ---- summarize_final.py: tolerances read from test_state.py instead of hard-coded
s = common((SRC / "evidence" / "summarize_final.py").read_text(encoding="utf-8"))
s = rep(s, 'lines.append("per-dataset absolute errors (run 1; tolerances 0.040 / 0.030 / 0.035):")',
        '''import re
_src = (Path(__file__).resolve().parents[3] / "tasks" / "task-381774" / "tests" / "test_state.py").read_text()
TOLS = [re.search(rf"^{k} = ([0-9.]+)", _src, re.M).group(1) for k in ("TOL_A", "TOL_RHO", "TOL_F")]
lines.append("per-dataset absolute errors (run 1; tolerances %s / %s / %s):" % tuple(TOLS))''')
(DST / "evidence" / "summarize_final.py").write_text(s, encoding="utf-8", newline="\n")

# ---- final_validation.sh
s = common((SRC / "evidence" / "final_validation.sh").read_text(encoding="utf-8"))
s = rep(s, "# Final-version validation of #381774 (2026-11-01), with the real images.",
        "# Final-version validation of #381774, with the real images.")
s = rep(s, "EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381774/evidence",
        "EV=${EV:-/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381774/evidence}")
s = rep(s, "W=$HOME/split394683-final", "W=${W:-$HOME/unrec381774-final}")
s = rep(s, "VIMG=unrec381774-verifier:local", "VIMG=${VIMG:-unrec381774-verifier:local}")
s = rep(s, "AIMG=unrec381774-agent:local", "AIMG=${AIMG:-unrec381774-agent:local}")
s = rep(s, "TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-381774", "TASK=${TASK:-/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-381774}")
s = rep(s, "CONTROLS_TMP=$HOME/split394683-controls", "CONTROLS_TMP=$HOME/unrec381774-controls")
s = rep(s, "OUT=$EV/logs/final", "OUT=${OUT:-$EV/logs/final}")
a = s.index("    python3 run_controls.py \"$TASK\" ${CONTROLS_LIST:-"); b = s.index("}", a) + 1
s = s[:a] + ('    python3 run_controls.py "$TASK" ${CONTROLS_LIST:-$(python3 -c "import json; print(\' \'.join(sorted(json.load(open(\'replay_answers.json\')))))" 2>/dev/null) '
             'nop poisson_only fixed_answer permuted crash_after_output needs_network unlisted_package direct_dependency extra_key '
             'duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry '
             'empty_workdir negative_zero}') + s[b:]
s = rep(s, "    # 2. the test session exceeds its wall-time bound (same test.sh with 3900 s replaced by 20 s)\n"
           "    sed 's/timeout --kill-after=20 6600 pytest/timeout --kill-after=5 20 pytest/'",
        "    # 2. the test session exceeds its wall-time bound (same test.sh with 4800 s replaced by 20 s)\n"
        "    sed 's/timeout --kill-after=20 4800 pytest/timeout --kill-after=5 20 pytest/'")
s = s.replace("splitprobe_", "unrecprobe_")
s = rep(s, "CONTROLS_OUT=control_results.json SKIP_BUILD=1", "CONTROLS_OUT=control_results.json SKIP_BUILD=1 VERIFIER_IMAGE=$VIMG")
s = s.replace("cd \"$EV\"", "cd \"$TASK/solution/evidence\"")
for bad in ("split", "394683", "6600", "trade"):
    assert bad not in s, (bad, [l for l in s.splitlines() if bad in l][:3])
(DST / "evidence" / "final_validation.sh").write_text(s, encoding="utf-8", newline="\n")
print("written")
