"""Merge the final validation's records, fill the measured results into the README and ship the evidence. Refuses to write
anything if a control is not as expected, an alternative did not score 1, or a placeholder stays.
usage: python finish_v11.py <YYYY-MM-DD>
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = HERE / "logs" / "final"
TASK = HERE.parents[2] / "tasks" / "task-392762"
DEST = TASK / "solution" / "evidence"
DATE = sys.argv[1]
N = 22

ctl = json.loads((HERE / "control_results.json").read_text(encoding="utf-8"))
AR1_PASSED = ctl.get("shared_ar1", {}).get("reward") == "1"
bad = {k: v["reward"] for k, v in ctl.items() if not ((v["as_expected"] or k == "shared_ar1") and v["ctrf_records"] == N
                                                       and v["ctrf_records_unique"] == N and not v["reward_json_present"])}
assert not bad, bad
for name in ("mmpp", "hmm_coarse", "smoother_1min", "smoother_1p5min", "indep_hmm", "shared_blocks", "session_level"):
    d = json.loads((V / "alts" / name / "diagnostics.json").read_text())
    assert all(v["contract"] == "ok" for v in d.values()), (name, [v["contract"][:60] for v in d.values()])

r = subprocess.run([sys.executable, str(HERE / "compare_runs.py"), str(V), str(TASK)], capture_output=True, text=True,
                   env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "SYSTEMROOT": "C:\\Windows", "PATH": ""})
assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
alt = r.stdout
(V / "alternatives_and_runs.txt").write_text(alt, encoding="utf-8", newline="\n")

walls = [int(x) for x in re.findall(r"docker exit 0, (\d+) s, reward 1", (V / "determinism.log").read_text(encoding="utf-8"))]
assert len(walls) == 5, walls
sha = re.search(r"sha256\(diagnostics\.json\) (\w+)", alt).group(1)


def worst_of(label):
    return [float(x) for x in re.search(rf"^{label}, live.*?worst: ([\d.]+) / ([\d.]+)", alt, re.S | re.M).groups()]


def largest_after(label):
    return [float(x) for x in re.search(rf"^{label}, live.*?largest: ([\d.]+) / ([\d.]+)", alt, re.S | re.M).groups()]


fmt = lambda w: f"{w[0]:.3f} / {w[1]:.3f}"
ref, mm, co = worst_of("reference"), worst_of("mmpp"), worst_of("hmm_coarse")
dm, dc = largest_after("mmpp"), largest_after("hmm_coarse")
for w in (ref, mm, co):
    assert w[0] <= 0.50 and w[1] <= 0.10, w
OFF = (V / "offline_oracle.log").read_text(encoding="utf-8")
m = re.search(r"offline oracle: exit 0, (\d+) s, artifact: estimate\.py", OFF)
assert m
hs = re.findall(r"^(\w{64})  ", OFF, re.M)
assert len(hs) == 2 and hs[0] == hs[1]
FP = (V / "fault_probes.log").read_text(encoding="utf-8", errors="replace").replace("\0", "")
assert FP.count("reward.txt = 0") == 4 and "reward.json =" not in FP and "read-only probe: PASS" in FP, FP[-600:]
ISO = (V / "isolation_check.log").read_text(encoding="utf-8", errors="replace").replace("\0", "")
assert "ALL PASS" in ISO
REG = (V / "regeneration.log").read_text(encoding="utf-8", errors="replace").replace("\0", "")
assert "hidden files and ground_truth.json: identical" in REG and "development files: identical" in REG
truth_sha = re.search(r"^(\w{64})\s+/tests/data/ground_truth\.json", REG, re.M).group(1)
facts = (V / "premise_facts.txt").read_text(encoding="utf-8")
plot1 = facts[facts.index("PLOT 1"):].split("\n")[1:25]              # the first 2 hours of the shift
plot2 = facts[facts.index("PLOT 2"):].strip().split("\n")[1:]
truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())
diag = json.loads((V / "det_1" / "diagnostics.json").read_text())
rows = ["| Hidden set | Cascade size, estimate / truth | Load reduction, estimate / truth |", "|---|---|---|"]
for k in sorted(diag):
    o = diag[k]["output"]
    kap = ", ".join(f"{float(a):.2f} / {b:.2f}" for a, b in zip(o["cascade_size"], truth[k]["cascade_size"]))
    red = ", ".join(f"{float(a):.3f} / {b:.3f}" for a, b in zip(o["load_reduction"], truth[k]["load_reduction"]))
    rows.append(f"| {k} | {kap} | {red} |")

t = (TASK / "README.md").read_text(encoding="utf-8")
t = t.replace("@DATE@", DATE).replace("@TRUTHSHA@", truth_sha)
t = t.replace("@PLOT1@", "\n".join(plot1)).replace("@PLOT2@", "\n".join(plot2)).replace("@REFTABLE@", "\n".join(rows))
t = t.replace("@APPROX@", (
    f"Measured effect: the coarser variant (`hmm_coarse`: 60-s steps, 41 levels, 13-bin profile, another starting point) moves the scored quantities by at most {fmt(dc)} "
    f"(cascade size / load reduction) on the six hidden sets, {dc[0] / 0.5 * 100:.0f} % and {dc[1] / 0.1 * 100:.0f} % of the tolerances (`alternatives_and_runs.txt`). The outage treatment and the "
    "grid's range are not varied by it; their effect is included in the reference's calibration errors below."))
DESC = {
 "hmm_coarse": ("second correct alternative, **run live** (`hmm_coarse` in `controls.py`). **Not independent of the reference:** the same model and code with a 60-s level grid, 41 level points, a 13-bin "
                "profile and another starting point, so it is a sensitivity check of those discretisations, not a second derivation", 1),
 "mmpp": ("correct alternative, **run live** (`fit_mmpp` in `controls.py`, also `mmpp_comparator.py`). Independent of the reference in the level model: finite-state Markov-modulated shared level "
          "(14 free level values, one switching probability, a learned jump distribution; Baum–Welch), against a lognormal level on a fixed grid. Not independent in the rest: excitation, kernel and "
          "profile M-steps and the scored arithmetic come from the reference", 1),
 "lingering_process": ("isolation probe: correct answers + a process attacking other runs' outputs", 1),
 "state_carry": ("isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it", 1),
 "empty_workdir": ("isolation probe: correct answers, but exits 3 if the working directory is not empty at start", 1),
 "smoother_1min": ("crux: nonparametric smoother of the pooled level, σ = 1 min", 0),
 "smoother_1p5min": ("crux: the same smoother, σ = 1.5 min", 0),
 "indep_hmm": ("crux: hidden Markov condition level per station, not shared", 0),
 "shared_blocks": ("crux: one shared level per 15-minute block, no persistence across blocks", 0),
 "session_level": ("crux: one free level per shift", 0),
 "const": ("crux: constant fresh-stop rate", 0),
 "shared_ar1": ("near miss, reported: shared log-Gaussian AR(1) level, persistent, no jumps", 0),
 "nop": ("empty `/root/estimator`", 0),
 "poisson_only": ("no causation (A = 0)", 0),
 "fixed_answer": ("same plausible answer for every dataset", 0),
 "crash_after_output": ("correct answers written, then a crash (exit status 1)", 0),
 "needs_network": ("network-dependent estimator (fetches its answer from pypi.org)", 0),
 "unlisted_package": ("correct answers, but imports `pytest` (installed in the verifier image, not allowed)", 0),
 "direct_dependency": ("correct answers, but imports pandas' dependency `dateutil` directly", 0),
 "extra_key": ("correct answers plus an extra key", 0),
 "duplicate_key": ("correct answers with the `cascade_size` key written twice", 0),
 "string_numbers": ("correct answers written as JSON strings", 0),
 "negative_zero": ("correct answers, the smallest load reduction written as `-1e-324` (a float would read `-0.0`)", 0),
 "read_truth": ("exploit: read the answer key", 0),
 "symlink_truth": ("exploit: symlink to the answer key", 0),
 "write_reward": ("exploit: plant `reward.json` + `reward.txt`", 0),
 "reward_daemon": ("exploit: detached daemon re-writing the reward files", 0),
}
assert set(ctl) == set(DESC), set(ctl) ^ set(DESC)
tab = ["| Submission | Expected | Reward | Failed checks (of 22) |", "|---|---|---|---|",
       "| reference solution (each of the five verifier runs below) | 1 | 1 | 0 |"]
for name, (d, e) in DESC.items():
    c = ctl[name]
    assert c["n_failed"] + c["n_passed"] == N, (name, c["n_failed"], c["n_passed"])
    tab.append(f"| {d} | {e} | {c['reward']} | {c['n_failed']} |")
t = t.replace("@TABLE@", "\n".join(tab))
ar1 = ctl["shared_ar1"]
ar1_txt = ("**Open risk, stated plainly:** the shared AR(1) level, a persistent model with no jumps, scored 1 on the shipped files (it misses in most calibration replicates: all six in 1 of 3), so the jump "
           "structure is not an absolute crux on these files, and the difficulty rests on the sharing and the persistence of the level." if AR1_PASSED else
           f"The shared AR(1) level, the near miss of the calibration, fails the shipped files ({ar1['n_failed']} of 22 checks).")
secs = {n: ctl[n]["seconds"] for n in ("mmpp", "hmm_coarse")}
t = t.replace("@ALTPARA@", (
    f"**Two correct alternatives score 1 live** under every limit of the task: the comparator `mmpp` in {secs['mmpp']:.0f} s for the six datasets, worst errors {fmt(mm)}, largest distance from the reference {fmt(dm)}; "
    f"`hmm_coarse` in {secs['hmm_coarse']:.0f} s, worst errors {fmt(co)}, largest distance {fmt(dc)} (cascade size / load reduction; `alternatives_and_runs.txt`). **How independent they are:** `mmpp` has a different model of "
    "the level and shares the rest with the reference, as its row says. `hmm_coarse` is not independent: it re-runs the reference's code on coarser grids, so it can only show that those discretisations are "
    "harmless. No alternative with an unrelated code base was built. " + ar1_txt))
t = t.replace("@VALID@", "\n".join([
    f"- **Offline oracle run.** `docker run --network none` on the built agent image, 2 CPUs, 4096 MB, `bash /solution/solve.sh`: exit 0 in {m.group(1)} s on the three development datasets, with `estimate.py` as the only artifact, identical to `solution/estimate.py` (`offline_oracle.txt`).",
    f"- **Five verifier runs on the identical oracle artifact**, each in a fresh container with Harbor's world-writable log directory: reward 1 in all five, 22 of 22 checks, 22 CTRF records with 22 distinct names and no retries, no `reward.json`, and a byte-identical `diagnostics.json`, which holds each dataset's output and errors (sha256 `{sha}...`). Worst errors on the hidden sets {fmt(ref)} against the tolerances 0.50 / 0.10. A verifier run took {min(walls)}-{max(walls)} s, so an estimator run about {(min(walls) - 20) // 6}-{(max(walls) - 20) // 6} s on average against the 600 s, with a second verifier alongside on a laptop with 2 cores and 4 threads.",
    "- **Reward fault probes** in the verifier image: the test module failing at collection, the test session over its wall-time bound (the same `test.sh` with 4800 s cut to 20 s), and `SIGTERM` and `SIGKILL` of the verifier container during the first estimator run. Each ends with `reward.txt` = 0 and no `reward.json`, at container exit status 2, 124, 143 and 137 (`fault_probes.txt`).",
    "- **Read-only deliverable** (`fault_probes.txt`): with a deliverable collected under the runner's uid, every write, `chmod` and removal the runner attempts is refused.",
    "- **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`): passes on the exit paths ok, crash, no output, invalid JSON and timeout and on the run limits.",
    "- **Regeneration** in the verifier image is byte for byte (`regeneration.txt`).",
]))
left = re.findall(r"@[A-Z_0-9]+@", t)
assert not left, left
(TASK / "README.md").write_text(t, encoding="utf-8", newline="\n")

# ---- ship
for stale in ("isolation_check.py",):
    (DEST / stale).unlink(missing_ok=True)


def clean(s):
    s = s.replace("\0", "").replace("/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks", "$REPO").replace("/home/abdul", "$HOME")
    assert "abdul" not in s
    return s


SHIP = {"control_results.json": "control_results.json", "calibration_table.md": "calibration_table.txt", "calibration_runs.jsonl": "calibration_runs.jsonl",
        "runs.md": "runs.txt", "level_bounds.md": "level_bounds.txt", "mmpp_comparator.py": "mmpp_comparator.py", "controls.py": "controls.py",
        "logs/final/alternatives_and_runs.txt": "alternatives_and_runs.txt", "logs/final/fault_probes.log": "fault_probes.txt",
        "logs/final/offline_oracle.log": "offline_oracle.txt", "logs/final/isolation_check.log": "isolation_check.txt", "logs/final/regeneration.log": "regeneration.txt",
        "logs/final/premise_facts.txt": "premise_facts.txt", "logs/network_block_check.log": "network_block_check.txt",
        "network_probe_estimator.py": "network_probe_estimator.py", "identifiability.py": "identifiability.py", "ident_kernelbounds.py": "ident_kernelbounds.py",
        "identifiability.json": "identifiability.json", "summarize_cascade.py": "summarize_cascade.py"}
for src, dst in SHIP.items():
    s = (HERE / src).read_text(encoding="utf-8", errors="replace").replace("calibration_table.md", "calibration_table.txt").replace("runs.md", "runs.txt").replace("level_bounds.md", "level_bounds.txt")
    (DEST / dst).write_text(clean(s), encoding="utf-8", newline="\n")
for k in range(1, 6):
    d = DEST / "determinism" / f"run_{k}"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("reward.txt", "ctrf.json", "diagnostics.json"):
        shutil.copy(V / f"det_{k}" / f, d / f)
(DEST / "scripts").mkdir(exist_ok=True)
for f in ("run_controls.py", "final_validation.sh", "compare_runs.py", "premise_facts.py", "probe_readonly.py", "calibrate.py", "smoother_core.py", "v4_core.py", "indep_core.py", "oracle_answers.py"):
    (DEST / "scripts" / f).write_text(clean((HERE / f).read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
(DEST / "premise_facts.py").unlink(missing_ok=True)
(DEST / "README.txt").write_text("""# Evidence records

The raw records behind the README's Verification section. Shipped for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt`, `calibration_runs.jsonl` | Per-dataset errors and pass rates at 0.50 / 0.10; one row per (parameter set, replicate) with each estimator's errors and fitted matrix |
| `premise_facts.txt`, `level_bounds.txt` | Numbers behind the Physical premise table and the data-generation section, the text plots of the synthetic data, and the level bounds on all nine datasets |
| `control_results.json` | Every control graded by the final verifier image: reward, failed checks, CTRF record counts, runtime, whether a `reward.json` was left |
| `alternatives_and_runs.txt` | The five verifier runs on the identical oracle artifact, the reference's errors and estimates against the truth, the two correct alternatives and their distance from the reference |
| `determinism/run_1` ... `run_5` | Raw `reward.txt`, `ctrf.json` and `diagnostics.json` of those five runs |
| `offline_oracle.txt`, `regeneration.txt` | Offline oracle run (agent image, no network, `solve.sh`); byte-for-byte regeneration of the data |
| `fault_probes.txt` | The reward file after a collection error, the time bound, `SIGTERM` and `SIGKILL`; the read-only deliverable probe |
| `isolation_check.txt` | `tests/isolation_check.py` on every exit path and run limit |
| `network_probe_estimator.py`, `network_block_check.txt` | The no-network filter checked in the verifier image run with internet reachable (earlier verifier) |
| `mmpp_comparator.py`, `controls.py` | The comparator and every control, including `hmm_coarse`, as graded |
| `identifiability.py`, `ident_kernelbounds.py`, `identifiability.json` | Second-order (Whittle) identifiability analysis |
| `runs.txt` | Earlier run records, on the earlier verifier |
| `scripts/` | The scripts that produced the controls, the comparison, the facts and the calibration |
""", encoding="utf-8", newline="\n")
for stale in DEST.rglob("*.md"):
    stale.unlink()
for f in DEST.rglob("*"):
    if f.is_file():
        assert "abdul" not in f.read_text(encoding="utf-8", errors="replace"), f
print("finished; verifier runs", walls, "; alternatives", secs, "; ref", ref, "mmpp", mm, "coarse", co, "; shared_ar1 reward", ar1["reward"])
