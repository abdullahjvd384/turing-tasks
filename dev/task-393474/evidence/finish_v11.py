"""Merge the final validation's records, fill the measured results into the README and ship the evidence. Refuses to write
anything if a control is not as expected, a live alternative did not score 1 or a placeholder stays.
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
TASK = HERE.parents[2] / "tasks" / "task-393474"
DEST = TASK / "solution" / "evidence"
DATE = sys.argv[1]
N = 34

ctl = {}
for s in "bc":
    ctl.update(json.loads((HERE / f"control_results_{s}.json").read_text(encoding="utf-8")))
bad = {k: v["reward"] for k, v in ctl.items() if not (v["as_expected"] and v["ctrf_records"] == N and v["ctrf_records_unique"] == N
                                                       and not v["reward_json_present"])}
assert not bad, bad
(HERE / "control_results.json").write_text(json.dumps(ctl, indent=1), encoding="utf-8", newline="\n")

r = subprocess.run([sys.executable, str(HERE / "compare_runs.py"), str(V), str(TASK)], capture_output=True, text=True,
                   env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "SYSTEMROOT": "C:\\Windows", "PATH": ""})
assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
alt = r.stdout
(V / "alternatives_and_runs.txt").write_text(alt, encoding="utf-8", newline="\n")

walls = [int(x) for x in re.findall(r"docker exit 0, (\d+) s, reward 1", (V / "determinism.log").read_text(encoding="utf-8"))]
assert len(walls) == 5, walls
sha = re.search(r"sha256\(diagnostics\.json\) (\w+)", alt).group(1)


def worst_of(label):
    m = re.search(rf"^{label}, live.*?worst: ([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S | re.M)
    return [float(x) for x in m.groups()]


def largest_after(label):
    m = re.search(rf"^{label}, live.*?largest: ([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S | re.M)
    return [float(x) for x in m.groups()]


fmt = lambda w: f"{w[0]:.3f} / {w[1]:.3f} / {w[2]:.3f} / {100 * w[3]:.1f} %"
ref, ind, exa = worst_of("reference"), worst_of("independent"), worst_of("exact_variant")
di, de = largest_after("independent"), largest_after("exact_variant")
out = [float(x) for x in re.search(r"outside the image.*?largest: ([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S).groups()]
for w in (ref, ind, exa):
    assert w[0] <= 0.025 and w[1] <= 0.015 and w[2] <= 0.035 and w[3] <= 0.185, w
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

t = (TASK / "README.md").read_text(encoding="utf-8")
t = t.replace("@REF_TIME@", (f"In the verifier image (2 CPUs) a verifier run of the six hidden datasets took {min(walls)} to {max(walls)} s including probes "
                             f"and cleanup, with up to two other verifier runs alongside on a laptop with 2 cores and 4 threads, so about "
                             f"{(min(walls) - 20) // 6} to {(max(walls) - 20) // 6} s per dataset on average (limit 600 s per dataset; the guard at 540 s did not change any output)."))
t = t.replace("@VALIDATION@", (
    f"**Validation runs** (final version, {DATE}; `solution/evidence/alternatives_and_runs.txt`, raw records in "
    "`solution/evidence/determinism/run_1` ... `run_5`). **Offline oracle run:** the agent image (`docker run --network none`, 2 CPUs, "
    f"4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development "
    f"datasets: exit 0, {m.group(1)} s (`offline_oracle.txt`). **Five verifier runs on that identical oracle artifact:** reward 1 each, 34 of 34 checks, "
    f"34 CTRF records with 34 distinct names and no retries, identical outcomes and byte-identical `diagnostics.json` in all five runs (sha256 `{sha}...`, fixed seed), "
    f"{min(walls)} to {max(walls)} s per run. Its worst errors on the hidden files: {fmt(ref)} (matrix entry / spectral radius / fraction / relative variance). "
    "**Reward fault probes** (`fault_probes.txt`): a test module that fails at collection, the test-session bound (shortened to 20 s for the probe), and `SIGTERM` and "
    "`SIGKILL` of the verifier during the first estimator run each leave `reward.txt = 0` and no `reward.json` (container exit 2, 124, 143, 137). **Read-only deliverable** "
    "(same file): with a deliverable collected under the runner's uid, every write, `chmod` and removal the runner attempts is refused. **Exit-path isolation** "
    "(`tests/isolation_check.py`, `isolation_check.txt`): passes on the exit paths ok, crash, no output, invalid JSON and timeout and on the run limits. **Regeneration** in the verifier "
    "image: every hidden file, `ground_truth.json` and every development file byte-identical (`regeneration.txt`)."))
DESC = json.loads((HERE / "control_descriptions.json").read_text(encoding="utf-8"))
rows = ["| Control | What it does | Expected | Reward | Failed checks |", "|---|---|---|---|---|",
        f"| `oracle` | {DESC['oracle']} | 1 | 1 | 0 of {N} |"]
for name, d in DESC.items():
    if name == "oracle":
        continue
    c = ctl[name]
    assert c["n_failed"] + c["n_passed"] == N, (name, c["n_failed"], c["n_passed"])
    rows.append(f"| `{name}` | {d} | {c['expected_reward']} | {c['reward']} | {c['n_failed']} of {N} |")
assert set(ctl) == set(DESC) - {"oracle"}, set(ctl) ^ (set(DESC) - {"oracle"})
t = t.replace("@TABLE@", "\n".join(rows))
secs = {n: ctl[n]["seconds"] for n in ("independent", "exact_variant")}
t = t.replace("@ALT_PARA@", (
    "**The two correct alternatives run live**, from their original files, in the verifier under every limit of the task, not by replay: "
    f"`independent` scored 1 in {secs['independent']:.0f} s for the six datasets, worst errors {fmt(ind)}; `exact_variant` scored 1 in {secs['exact_variant']:.0f} s, worst errors {fmt(exa)} "
    f"(same order as above). Their largest distance from the reference: `independent` {fmt(di)}, `exact_variant` {fmt(de)} (`alternatives_and_runs.txt`). "
    f"`exact_variant` inherits the reference's 540-s guard. With other verifier runs alongside it took about {(secs['exact_variant'] - 20) / 6:.0f} s per dataset on average, so the guard "
    "stopped at least some of its chains before the 700 sweeps (the estimate then averages the second half of the completed sweeps); its 700 sweeps take 452 s on the largest file with one other "
    "fit alongside (`timing_probe.txt`), and its 12 calibration fits ran all 700 sweeps. `independent` has no guard and took about "
    f"{(secs['independent'] - 20) / 6:.0f} s per dataset on average; a first attempt on a host running three verifiers at once exceeded the 600-s limit on four datasets, scored 0 and was repeated (`host_load_timeouts.txt`). "
    "**How independent they are:** `independent` is the alternative with a different model of the level and of the salience, and it shares the rest with the reference, as its row says. "
    "`exact_variant` is not independent: it re-runs the reference's own code with the approximations removed, so it can only show that those approximations are harmless, "
    "not that the reference's derivation is right. No alternative with an unrelated code base was built. "
    "The tolerance rule rests on the 48 calibration fits, computed outside the image by the same code: another operating system or build can take a slightly different stochastic "
    f"path (the reference's answers differ from its stored fits by at most {fmt(out)}), and the live errors above stay within the same tolerances.\n\n"
    "Every control that omits the salience or the co-evoked crux, or the level, scores 0 and fails on all six files (worst check per file over its tolerance, "
    "`solution/evidence/control_margins.txt`: `plain` 4.7 to 5.2, `warmstart` 2.9 to 5.1, `nolevel` 1.9 to 3.6, `nocm` and the smoothers above 10). Open risk, stated plainly: "
    "`hourblocks` (a free hourly level, otherwise the reference) fails only hidden_5, by 1.03 times the spectral-radius bound, and passes the other five files (0.43 to 0.82); the level "
    "is therefore a weak crux in this task, and the difficulty rests on the salience and the co-evoked clusters."))
left = re.findall(r"@[A-Z_]+@", t)
assert not left, left
(TASK / "README.md").write_text(t, encoding="utf-8", newline="\n")

# ---- ship
for stale in ("validation.txt", "isolation_check.py"):
    (DEST / stale).unlink(missing_ok=True)


def clean(s):
    s = s.replace("\0", "").replace("/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks", "$REPO").replace("/home/abdul", "$HOME")
    assert "abdul" not in s
    return s


for src, dst in {"control_results.json": "control_results.json", "run_controls.py": "run_controls.py", "controls.py": "controls.py",
                 "collect_answers.py": "collect_answers.py", "final_validation.sh": "final_validation.sh", "compare_runs.py": "compare_runs.py",
                 "probe_readonly.py": "probe_readonly.py", "replay_answers.json": "replay_answers.json",
                 "logs/final/alternatives_and_runs.txt": "alternatives_and_runs.txt", "logs/final/fault_probes.log": "fault_probes.txt",
                 "logs/final/offline_oracle.log": "offline_oracle.txt", "logs/final/isolation_check.log": "isolation_check.txt",
                 "logs/final/regeneration.log": "regeneration.txt", "logs/final/timing_probe.txt": "timing_probe.txt", "logs/final/host_load_timeouts.txt": "host_load_timeouts.txt",
                 "time_alternatives.py": "time_alternatives.py"}.items():
    (DEST / dst).write_text(clean((HERE / src).read_text(encoding="utf-8", errors="replace")), encoding="utf-8", newline="\n")
for k in range(1, 6):
    d = DEST / "determinism" / f"run_{k}"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("reward.txt", "ctrf.json", "diagnostics.json"):
        shutil.copy(V / f"det_{k}" / f, d / f)
for f in DEST.rglob("*"):
    if f.is_file() and f.suffix in (".txt", ".py", ".sh", ".json", ".jsonl"):
        assert "abdul" not in f.read_text(encoding="utf-8", errors="replace"), f
print("finished; verifier runs", walls, "; alternatives", secs, "; ref", ref, "ind", ind, "exa", exa)
