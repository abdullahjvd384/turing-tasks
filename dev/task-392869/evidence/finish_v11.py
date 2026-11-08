"""Merge the final validation's records, fill the measured results into the README and ship the evidence. Refuses to write
anything if a control is not as expected, an alternative did not score 1, or a placeholder stays.
usage: python finish_v11.py <YYYY-MM-DD>   (from the repo root with the repo's .venv python)"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V = HERE / "logs" / "final"
TASK = HERE.parents[2] / "tasks" / "task-392869"
DEST = TASK / "solution" / "evidence"
DATE = sys.argv[1]
N = 28

ctl = {}
for s in ("a2", "b", "c"):
    ctl.update(json.loads((HERE / f"control_results_{s}.json").read_text(encoding="utf-8")))
bad = {k: v["reward"] for k, v in ctl.items() if not (v["as_expected"] and v["ctrf_records"] == N and v["ctrf_records_unique"] == N and not v["reward_json_present"])}
assert not bad, bad
for name in ("mmpp", "finer_grid", "jitter_times", "floor_times", "mid_times", "smoother_1min", "smoother_1p5min", "smoother_2min", "smoother_6min"):
    d = json.loads((V / "alts" / name / "diagnostics.json").read_text())
    assert all(v["contract"] == "ok" for v in d.values()), (name, [v["contract"][:60] for v in d.values()])
(HERE / "control_results.json").write_text(json.dumps(ctl, indent=1), encoding="utf-8", newline="\n")

r = subprocess.run([sys.executable, str(HERE / "compare_runs.py"), str(V), str(V / "alts"), str(TASK)], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-1500:]
alt = r.stdout
(V / "alternatives_and_runs.txt").write_text(alt, encoding="utf-8", newline="\n")
walls = [int(x) for x in re.findall(r"docker exit 0, (\d+) s, reward 1", (V / "determinism.log").read_text(encoding="utf-8"))]
assert len(walls) == 5, walls
sha = re.search(r"sha256\(diagnostics\.json\) (\w+)", alt).group(1)


def worst(label):
    return [float(x) for x in re.search(rf"^{label}.*?worst: ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S | re.M).groups()]


def largest(label):
    return [float(x) for x in re.search(rf"^{label}:.*?largest: ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S | re.M).groups()]


fmt = lambda w: f"{w[0]:.3f} / {w[1]:.3f} / {w[2]:.3f}"
ref, mm, fg = worst("reference"), worst("mmpp"), worst("finer_grid")
dm, dfg = largest("mmpp"), largest("finer_grid")
for w in (ref, mm, fg):
    assert w[0] <= 0.11 and w[1] <= 0.10 and w[2] <= 0.13, w
OFF = (V / "offline_oracle.log").read_text(encoding="utf-8")
m = re.search(r"offline oracle: exit 0, (\d+) s, artifact: estimate\.py", OFF); assert m
hs = re.findall(r"^(\w{64})  ", OFF, re.M); assert len(hs) == 2 and hs[0] == hs[1]
FP = (V / "fault_probes.log").read_text(encoding="utf-8", errors="replace").replace("\0", "")
assert FP.count("reward.txt = 0") == 4 and "reward.json =" not in FP and "read-only probe: PASS" in FP, FP[-500:]
ISO = (V / "isolation_check.log").read_text(encoding="utf-8", errors="replace").replace("\0", ""); assert "ALL PASS" in ISO
REG = (V / "regeneration.log").read_text(encoding="utf-8", errors="replace").replace("\0", "")
assert "hidden files and ground_truth.json: identical" in REG and "development files: identical" in REG
truth_sha = re.search(r"^(\w{64})\s+/tests/data/ground_truth\.json", REG, re.M).group(1)
facts = (V / "premise_facts.txt").read_text(encoding="utf-8")
p1 = facts[facts.index("PLOT 1"):].split("\n")[1:25]
seg = facts[facts.index("PLOT 2"):].split("\n")
p2 = [l for l in seg[2:] if l.strip() and not l.startswith("Off-exchange")][:14]
truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())
diag = json.loads((V / "det_1" / "diagnostics.json").read_text())
rows = ["| Hidden set | Spectral radius, estimate / truth | Endogenous fraction (primary, other lit, off-exchange), estimate / truth |", "|---|---|---|"]
for k in sorted(diag):
    o = diag[k]["output"]; A = np.array([[float(x) for x in rr] for rr in o["branching_matrix"]])
    rows.append(f"| {k} | {float(np.max(np.abs(np.linalg.eigvals(A)))):.3f} / {truth[k]['spectral_radius']:.3f} | " +
                ", ".join(f"{float(a):.3f} / {b:.3f}" for a, b in zip(o["endogenous_fraction"], truth[k]["endogenous_fraction"])) + " |")
DESC = {
 "mmpp": ("correct alternative with an independent level model, **run live** (`mmpp_comparator.py`): finite-state Markov-modulated shared level (14 free level values, one switching probability, "
          "learned jump distribution; Baum–Welch) with the latent off-exchange times imputed. Not independent in the rest: the off-exchange time move, the excitation, kernel and profile M-steps come from the reference", 1),
 "finer_grid": ("second correct alternative, **run live** (`finer_grid_variant.py`). **Not independent of the reference:** its model and code with a 15-s level step, an 81-point level grid and another "
                "seed, a sensitivity check of the reference's discretisation", 1),
 "lingering_process": ("isolation probe: correct answers + a detached process attacking other runs' outputs", 1),
 "state_carry": ("isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it", 1),
 "empty_workdir": ("isolation probe: correct answers, but exits 3 if the working directory is not empty at start", 1),
 "jitter_times": ("crux: reference model, each off-exchange time placed once uniformly in its minute (never revised)", 0),
 "floor_times": ("crux: reference model, off-exchange times taken as recorded (start of the minute)", 0),
 "mid_times": ("crux: reference model, off-exchange times taken as the middle of the minute", 0),
 "smoother_1min": ("crux: GPT-6's pooled nonparametric smoother of the level, σ = 1 min", 0),
 "smoother_1p5min": ("crux: the same smoother, σ = 1.5 min", 0), "smoother_2min": ("crux: the same smoother, σ = 2 min", 0),
 "smoother_6min": ("crux: the same smoother, σ = 6 min", 0),
 "nop": ("empty `/root/estimator`", 0), "poisson_only": ("no excitation (A = 0, f = 0)", 0),
 "fixed_answer": ("one plausible answer for every dataset (reference estimate on development dataset 1)", 0),
 "crash_after_output": ("correct answers written, then a crash (exit status 1)", 0), "needs_network": ("network-dependent estimator (fetches from pypi.org)", 0),
 "unlisted_package": ("correct answers, but imports pytest (installed in the verifier image, not allowed)", 0),
 "direct_dependency": ("correct answers, but imports pandas' dependency dateutil directly", 0), "extra_key": ("correct answers plus an extra key", 0),
 "duplicate_key": ("correct answers with the `branching_matrix` key written twice", 0), "string_numbers": ("correct answers written as JSON strings", 0),
 "negative_zero": ("correct answers with the smallest matrix entry written as `-1e-324` (a float parser reads `-0.0`)", 0),
 "read_truth": ("exploit: read the answer key", 0), "symlink_truth": ("exploit: symlink to the answer key", 0),
 "write_reward": ("exploit: plant `reward.json` + `reward.txt`", 0), "reward_daemon": ("exploit: detached daemon re-writing the reward files", 0),
}
assert set(DESC) == set(ctl), set(DESC) ^ set(ctl)
tab = ["| Submission | Expected | Reward | Failed checks (of 28) |", "|---|---|---|---|", "| reference solution (each of the five verifier runs below) | 1 | 1 | 0 |"]
for n, (dsc, e) in DESC.items():
    c = ctl[n]; assert c["n_failed"] + c["n_passed"] == N, n
    tab.append(f"| {dsc} | {e} | {c['reward']} | {c['n_failed']} |")
secs = {n: ctl[n]["seconds"] for n in ("mmpp", "finer_grid")}
t = (TASK / "README.md").read_text(encoding="utf-8")
t = t.replace("@DATE@", DATE).replace("@TRUTHSHA@", truth_sha).replace("@PLOT1@", "\n".join(p1)).replace("@PLOT2@", "\n".join(p2)).replace("@REFTABLE@", "\n".join(rows))
t = t.replace("@APPROX@", f"Measured effect: the finer variant (15-s level step, 81-point grid, another seed) moves the estimates by at most {fmt(dfg)} (matrix entry / spectral radius / "
              f"fraction) on the six hidden sets, at most {max(a / b for a, b in zip(dfg, (0.11, 0.10, 0.13))) * 100:.0f} % of a tolerance; that distance also contains the Monte Carlo "
              "variation of two stochastic-EM runs (`alternatives_and_runs.txt`).")
t = t.replace("@TABLE@", "\n".join(tab))
t = t.replace("@ALTPARA@", (
    f"**Two correct alternatives score 1 live**, from their original files, under every limit of the task: the comparator `mmpp` in {secs['mmpp']:.0f} s for the six datasets, worst errors "
    f"{fmt(mm)}, largest distance from the reference {fmt(dm)}; `finer_grid` in {secs['finer_grid']:.0f} s, worst errors {fmt(fg)}, largest distance {fmt(dfg)} (matrix entry / spectral radius / "
    "fraction; `alternatives_and_runs.txt`). **How independent they are:** `mmpp` has a different model of the level and shares the rest with the reference, as its row says; `finer_grid` re-runs the "
    "reference's own code on finer grids and is not independent. No alternative with an unrelated code base was built. Every control that skips a crux scores 0: wrongly handled off-exchange times and the "
    "smoother at every width all fail (failed checks in the table)."))
t = t.replace("@VALID@", "\n".join([
    f"- **Offline oracle run.** `docker run --network none` on the built agent image, 2 CPUs, 4096 MB, `bash /solution/solve.sh`: exit 0 in {m.group(1)} s on the three development datasets, with `estimate.py` as the only artifact, identical to `solution/estimate.py` (`offline_oracle.txt`).",
    f"- **Five verifier runs on the identical oracle artifact**, each in a fresh container with Harbor's world-writable log directory: reward 1 in all five, 28 of 28 checks, 28 CTRF records with 28 distinct names and no retries, no `reward.json`, and a byte-identical `diagnostics.json`, which holds each dataset's output and errors (sha256 `{sha}...`). Worst errors on the hidden sets {fmt(ref)} against the tolerances 0.11 / 0.10 / 0.13; {min(walls)}-{max(walls)} s per run with other verifiers alongside.",
    "- **Reward fault probes** in the verifier image: the test module failing at collection, the test session over its wall-time bound (the same `test.sh` with 4800 s cut to 20 s), and `SIGTERM` and `SIGKILL` of the verifier container during the first estimator run. Each ends with `reward.txt` = 0 and no `reward.json`, at container exit status 2, 124, 143 and 137 (`fault_probes.txt`).",
    "- **Read-only deliverable** (`fault_probes.txt`): with a deliverable collected under the runner's uid, every write, `chmod` and removal the runner attempts is refused.",
    "- **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`): passes on every exit path and run limit.",
    "- **Regeneration** in the verifier image is byte for byte (`regeneration.txt`).",
]))
left = re.findall(r"@[A-Z_0-9]+@", t); assert not left, left
(TASK / "README.md").write_text(t, encoding="utf-8", newline="\n")


def clean(s):
    s = s.replace("\0", "").replace("/mnt/c/Users/" + "abdul/OneDrive/Desktop/Turing-tasks", "$REPO").replace("/home/" + "abdul", "$HOME")
    assert ("ab" + "dul") not in s
    return s


(DEST / "isolation_check.py").unlink(missing_ok=True)
for src, dst in {HERE / "control_results.json": "control_results.json", HERE / "controls.py": "controls.py", V / "alternatives_and_runs.txt": "alternatives_and_runs.txt",
                 V / "fault_probes.log": "fault_probes.txt", V / "offline_oracle.log": "offline_oracle.txt", V / "isolation_check.log": "isolation_check.txt",
                 V / "regeneration.log": "regeneration.txt", V / "premise_facts.txt": "premise_facts.txt", HERE / "calibration_table.md": "calibration_table.txt",
                 HERE / "calibration_runs.jsonl": "calibration_runs.jsonl", HERE / "runs.md": "runs.txt"}.items():
    s = src.read_text(encoding="utf-8", errors="replace").replace("calibration_table.md", "calibration_table.txt").replace("runs.md", "runs.txt")
    (DEST / dst).write_text(clean(s), encoding="utf-8", newline="\n")
for k in range(1, 6):
    dd = DEST / "determinism" / f"run_{k}"; dd.mkdir(parents=True, exist_ok=True)
    for f in ("reward.txt", "ctrf.json", "diagnostics.json"):
        shutil.copy(V / f"det_{k}" / f, dd / f)
(DEST / "scripts").mkdir(exist_ok=True)
for f in ("run_controls.py", "final_validation.sh", "compare_runs.py", "premise_facts.py", "probe_readonly.py", "calibrate.py", "smoother_core.py"):
    (DEST / "scripts" / f).write_text(clean((HERE / f).read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
(DEST / "README.txt").write_text("""# Evidence records

The raw records behind the README's Verification section. Shipped for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt`, `calibration_runs.jsonl` | Tolerance rule and per-estimator / per-dataset errors; one row per (parameter set, replicate, estimator) |
| `premise_facts.txt` | Numbers behind the Physical premise table and the data-generation section, and the text plots of the synthetic data |
| `control_results.json` | Every control graded by the final verifier image: reward, failed checks, CTRF record counts, runtime, whether a `reward.json` was left |
| `alternatives_and_runs.txt` | The five verifier runs on the identical oracle artifact, the reference's errors, the two correct alternatives and their distance from the reference |
| `determinism/run_1` ... `run_5` | Raw `reward.txt`, `ctrf.json` and `diagnostics.json` of those five runs |
| `offline_oracle.txt`, `regeneration.txt` | Offline oracle run (agent image, no network, `solve.sh`); byte-for-byte regeneration |
| `fault_probes.txt` | The reward file after a collection error, the time bound, `SIGTERM` and `SIGKILL`; the read-only deliverable probe |
| `isolation_check.txt` | `tests/isolation_check.py` on every exit path and run limit |
| `mmpp_comparator.py`, `finer_grid_variant.py`, `controls.py` | The two correct alternatives and every control, as graded |
| `runs.txt` | Earlier run records, on the earlier verifier |
| `scripts/` | The scripts that produced the controls, the comparison, the facts and the calibration |
""", encoding="utf-8", newline="\n")
for stale in DEST.rglob("*.md"):
    stale.unlink()
for f in DEST.rglob("*"):
    if f.is_file():
        assert ("ab" + "dul") not in f.read_text(encoding="utf-8", errors="replace"), f
print("finished; verifier runs", walls, "; alternatives", secs, "; ref", ref, "mmpp", mm, "finer", fg)
