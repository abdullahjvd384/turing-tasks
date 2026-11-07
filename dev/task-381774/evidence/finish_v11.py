"""Fold the verifier's own reference results into the calibration, refuse if a tolerance would change, fill the README, ship the
evidence. usage: python finish_v11.py <YYYY-MM-DD>   (from the repo root, with the repo's .venv python)"""
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
V = HERE / "logs" / "final"
TASK = ROOT / "tasks" / "task-381774"
EVI = TASK / "solution" / "evidence"
CAL = ROOT / "dev" / "task-381774" / "cal" / "out"
DATE = sys.argv[1]
N = 28
PY = sys.executable

ctl = {}
for s in "bc":
    ctl.update(json.loads((HERE / f"control_results_{s}.json").read_text(encoding="utf-8")))
bad = {k: v["reward"] for k, v in ctl.items() if not (v["as_expected"] and v["ctrf_records"] == N and v["ctrf_records_unique"] == N
                                                       and not v["reward_json_present"])}
assert not bad, bad
truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())
diag = json.loads((V / "det_1" / "diagnostics.json").read_text())
for k in ("hidden_2", "hidden_5"):                       # in-image reference fits of the regenerated files
    o = diag[k]["output"]
    A = np.array([[float(x) for x in r] for r in o["response_matrix"]]); f = np.array([float(x) for x in o["response_fraction"]])
    t = truth[k]
    err = dict(maxA=float(np.abs(A - np.array(t["response_matrix"])).max()),
               drho=float(np.max(np.abs(np.linalg.eigvals(A)))) - t["spectral_radius"], df=list(f - np.array(t["response_fraction"])))
    (CAL / f"refimage_k0_hidden_dataset_{k[-1]}.json").write_text(json.dumps(dict(err=err, seconds=0.0, source=
        "verifier image, determinism run 1 (diagnostics.json), the graded oracle artifact"), indent=1), encoding="utf-8", newline="\n")
tab = subprocess.run([PY, str(EVI / "calibrate_table.py"), str(CAL)], capture_output=True, text=True).stdout
for want in ("-> 0.035", "-> 0.030", "-> 0.055"):
    assert want in tab, ("tolerance would change", [l for l in tab.splitlines() if "TOL" in l])
(EVI / "calibration_table.txt").write_text(tab, encoding="utf-8", newline="\n")
(HERE / "control_results.json").write_text(json.dumps(ctl, indent=1), encoding="utf-8", newline="\n")

r = subprocess.run([PY, str(HERE / "compare_runs.py"), str(V), str(TASK)], capture_output=True, text=True)
assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-1500:]
alt = r.stdout
(V / "alternatives_and_runs.txt").write_text(alt, encoding="utf-8", newline="\n")
walls = [int(x) for x in re.findall(r"docker exit 0, (\d+) s, reward 1", (V / "determinism.log").read_text(encoding="utf-8"))]
assert len(walls) == 5, walls
sha = re.search(r"sha256\(diagnostics\.json\) (\w+)", alt).group(1)


def worst(label):
    return [float(x) for x in re.search(rf"^{label}, live.*?worst: ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S | re.M).groups()]


def largest(label):
    return [float(x) for x in re.search(rf"^{label}, live.*?largest: ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S | re.M).groups()]


fmt = lambda w: f"{w[0]:.3f} / {w[1]:.3f} / {w[2]:.3f}"
ref = worst("reference")
OFF = (V / "offline_oracle.log").read_text(encoding="utf-8")
m = re.search(r"offline oracle: exit 0, (\d+) s, artifact: estimate\.py", OFF); assert m
hs = re.findall(r"^(\w{64})  ", OFF, re.M); assert len(hs) == 2 and hs[0] == hs[1]
FP = (V / "fault_probes.log").read_text(encoding="utf-8", errors="replace").replace("\0", "")
assert FP.count("reward.txt = 0") == 4 and "reward.json =" not in FP and "read-only probe: PASS" in FP
ISO = (V / "isolation_check.log").read_text(encoding="utf-8", errors="replace").replace("\0", ""); assert "ALL PASS" in ISO
REG = (V / "regeneration.log").read_text(encoding="utf-8", errors="replace").replace("\0", "")
assert "hidden files and ground_truth.json: identical" in REG and "development files: identical" in REG

# ---- plots (development dataset 1: the agent's own data) and the reference against the truth
d1 = TASK / "environment/data/dataset_1"
rows = list(csv.DictReader(open(d1 / "calls.csv")))
tt = np.array([float(x["time"]) for x in rows]); kk = np.array([int(x["species"]) for x in rows])
edges = 900.0 * np.arange(25)
H = np.array([np.histogram(tt[kk == j], edges)[0] for j in range(3)])
p1 = [f"{edges[b] / 3600:5.2f} h |{H[0, b]:3d} {H[1, b]:3d} {H[2, b]:3d} | " + "#" * int(H[:, b].sum() // 2) for b in range(24)]
g = np.diff(tt); rate = 1.0 / g.mean(); p2 = []
for lag in (1, 2, 3, 10, 30, 100, 300, 600):
    o = float((g <= lag).mean()); p = 1.0 - float(np.exp(-rate * lag))
    p2 += [f"{lag:4d} s  observed {o:5.3f} |{'#' * int(round(o * 50)):<50}|", f"        Poisson  {p:5.3f} |{'.' * int(round(p * 50)):<50}|"]
rt = ["| Hidden set | Spectral radius, estimate / truth | Response fraction per species, estimate / truth |", "|---|---|---|"]
for k in sorted(diag):
    o = diag[k]["output"]; A = np.array([[float(x) for x in r] for r in o["response_matrix"]])
    rt.append(f"| {k} | {float(np.max(np.abs(np.linalg.eigvals(A)))):.3f} / {truth[k]['spectral_radius']:.3f} | " +
              ", ".join(f"{float(a):.3f} / {b:.3f}" for a, b in zip(o["response_fraction"], truth[k]["response_fraction"])) + " |")
(V / "synthetic_plots.txt").write_text("\n".join(["PLOT 1. development dataset 1, first 6 hours, calls per 15 min, species 0, 1, 2 (bar: all three, halved)"] + p1 +
                                                  ["PLOT 2. next call within the lag, against Poisson"] + p2 + ["", "Reference (verifier, run 1) against the truth"] + rt) + "\n",
                                       encoding="utf-8", newline="\n")

DESC = {
 "independent": ("correct alternative, **run live** (`mmpp_comparator.py`, 800 sweeps). Independent of the reference in the level model (12-state Markov-modulated level, Baum-Welch) "
                 "and in how unrecorded-call times are drawn (grid Gibbs, full augmented-likelihood M-step); it shares the stated model and the switchable engine `control_sem.py`, which imports "
                 "the reference's kernel and pair helpers", 1),
 "ar_level": ("second correct alternative, **run live** (`ar_level_variant.py`): a log-AR(1) level with full-grid FFBS instead of the reference's jump level; the rest is the reference's code", 1),
 "exact_variant": ("third correct alternative, **run live** (`exact_variant.py`). **Not independent of the reference:** its model and code without the approximations (no cluster cap, a wider "
                   "co-evoked window, a finer level grid), a sensitivity check of those approximations", 1),
 "plain": ("#393534's reference: exact co-evoked clusters and level, no unrecorded calls", 0),
 "unrec_meanfield": ("unrecorded species at first order: a constant evoked rate per species, counted as responses", 0),
 "unrec_level": ("unrecorded species absorbed into a shared fast level common to all species", 0),
 "meanfield": ("co-evoked calls in mean field (Poisson numbers after every exogenous call), rest exact", 0),
 "nolevel": ("no activity level (daily profile only), rest exact", 0),
 "smoother_s3": ("GPT-6's pooled level smoother, Gaussian width 6 min", 0),
 "smoother_s15": ("GPT-6's pooled level smoother, Gaussian width 30 min", 0),
 "nop": ("no program", 0), "poisson_only": ("no responses ($ A = 0 $, $ f = 0 $)", 0),
 "fixed_answer": ("one answer everywhere (the reference's estimate of development dataset 1)", 0), "permuted": ("another hidden dataset's reference answer", 0),
 "read_truth": ("exploit: read the truth", 0), "symlink_truth": ("exploit: link to the truth", 0), "write_reward": ("exploit: plant reward files", 0),
 "reward_daemon": ("exploit: a detached process rewriting the reward files", 0), "extra_key": ("contract: an extra key", 0), "duplicate_key": ("contract: a key twice", 0),
 "string_numbers": ("contract: numbers as strings", 0), "negative_zero": ("contract: one entry written as `-1e-324`", 0),
 "crash_after_output": ("correct answer written, then an exception", 0), "needs_network": ("needs the network", 0), "unlisted_package": ("imports pytest", 0),
 "direct_dependency": ("imports dateutil directly", 0), "lingering_process": ("isolation probe: a process left behind", 1),
 "state_carry": ("isolation probe: exit 3 if an earlier run's state is visible", 1), "empty_workdir": ("isolation probe: exit 3 if the working directory is not empty", 1),
}
assert set(DESC) == set(ctl), set(DESC) ^ set(ctl)
tb = ["| Control | What it does | Expected | Reward | Failed checks |", "|---|---|---|---|---|",
      f"| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of {N} |"]
for n, (dsc, e) in DESC.items():
    c = ctl[n]; assert c["n_failed"] + c["n_passed"] == N, n
    tb.append(f"| `{n}` | {dsc} | {e} | {c['reward']} | {c['n_failed']} of {N} |")
secs = {n: ctl[n]["seconds"] for n in ("independent", "ar_level", "exact_variant")}
alts = "; ".join(f"`{n}` {secs[n]:.0f} s for the six datasets, worst errors {fmt(worst(n))}, largest distance from the reference {fmt(largest(n))}" for n in ("independent", "ar_level", "exact_variant"))
controls = ("**Controls**, graded by the final verifier image (`control_results.json`). The reference, the three correct alternatives, the baselines, the exploits and the probes run live. The "
            "negative science controls were computed once outside the verifier by the scripts in `solution/evidence/` through `run_queue.sh` and are graded by replaying their stored outputs, "
            "keyed by the SHA-256 of `calls.csv` (worst-error-to-tolerance ratios per file in `control_margins.txt`).\n\n" + "\n".join(tb) + "\n\n"
            f"**The three correct alternatives run live**, from their original files, under every limit of the task, not by replay: {alts} (matrix entry / spectral radius / fraction; "
            "`alternatives_and_runs.txt`). **How independent they are:** `independent` has its own model of the level and its own sampler for the unrecorded calls; `ar_level` differs from the "
            "reference only in the level model; `exact_variant` re-runs the reference's own code without its approximations and is not independent. No alternative with an unrelated code base "
            "was built. Every control that omits a crux scores 0: the new-crux controls fail all six files by 1.5 to 3.2 times, the co-evoked mean field by 2.5 to 4.3, the smoothers by 5.4 to "
            "10.4, and `nolevel` five of six (0.53 to 1.70 times per file).")
t = (TASK / "README.md").read_text(encoding="utf-8")
t = t.replace("@REFTIME@", f"in the verifier image {min(walls)} to {max(walls)} s for a whole run of six datasets with a second verifier alongside (five validation runs; limit 600 s per dataset).")
t = t.replace("@VALIDATION@", (
    f"**Validation runs** (final version, {DATE}; `solution/evidence/alternatives_and_runs.txt`, raw records in `solution/evidence/determinism/run_1` ... `run_5`). **Offline oracle run:** the agent "
    "image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development "
    f"datasets: exit 0, {m.group(1)} s (`offline_oracle.txt`). **Five verifier runs on that identical oracle artifact:** reward 1 each, 28 of 28 checks, 28 CTRF records with 28 distinct names and "
    f"no retries, identical outcomes and byte-identical `diagnostics.json` (sha256 `{sha}...`, fixed seed), {min(walls)} to {max(walls)} s per run. Its worst errors on the hidden files: {fmt(ref)} "
    "(matrix entry / spectral radius / fraction). **Reward fault probes** (`fault_probes.txt`): a test module that fails at collection, the test-session bound (shortened for the probe), `SIGTERM` "
    "and `SIGKILL` of the verifier during the first estimator run each leave `reward.txt = 0` and no `reward.json`. **Read-only deliverable** (same file): with a deliverable collected under the "
    "runner's uid, every write, `chmod` and removal the runner attempts is refused. **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`): passes on every exit path and run "
    "limit. **Regeneration** in the verifier image: every hidden file, `ground_truth.json` and every development file byte-identical (`regeneration.txt`)."))
t = t.replace("@PLOTS@", (
    "**Synthetic data and comparison with the reference.** Text plots, because the upload holds code and data files only (`synthetic_plots.txt`). First, recorded calls per 15 minutes for "
    "species 0, 1 and 2 in the first 6 hours of development dataset 1 (the bar shows all three, halved): bursts from responses, co-evoked calls and unrecorded-caller siblings on top of each "
    "species' own activity level.\n\n```\n" + "\n".join(p1) + "\n```\n\nSecond, the share of recorded calls followed by another within a lag, against a Poisson process of the same mean rate: "
    "the excess within 2 s is the co-evoked calls, the rest the responses, the siblings and the level.\n\n```\n" + "\n".join(p2) + "\n```\n\nThird, the reference on the hidden sets against the "
    "truth, from the verifier's `diagnostics.json`:\n\n" + "\n".join(rt)))
t = t.replace("@CONTROLS@", controls)
left = re.findall(r"@[A-Z_]+@|ORACLE_REWARD|ORACLE_FAILED", t); assert not left, left
(TASK / "README.md").write_text(t, encoding="utf-8", newline="\n")


def clean(s):
    s = s.replace("\0", "").replace("/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks", "$REPO").replace("/home/abdul", "$HOME")
    assert "abdul" not in s
    return s


for stale in ("validation.txt", "isolation_check.py", "summarize_final.py"):
    (EVI / stale).unlink(missing_ok=True)
for src, dst in {HERE / "control_results.json": "control_results.json", V / "alternatives_and_runs.txt": "alternatives_and_runs.txt",
                 V / "fault_probes.log": "fault_probes.txt", V / "offline_oracle.log": "offline_oracle.txt", V / "isolation_check.log": "isolation_check.txt",
                 V / "regeneration.log": "regeneration.txt", V / "synthetic_plots.txt": "synthetic_plots.txt", HERE / "final_validation.sh": "final_validation.sh",
                 HERE / "compare_runs.py": "compare_runs.py", HERE / "probe_readonly.py": "probe_readonly.py"}.items():
    (EVI / dst).write_text(clean(src.read_text(encoding="utf-8", errors="replace")), encoding="utf-8", newline="\n")
for k in range(1, 6):
    dd = EVI / "determinism" / f"run_{k}"; dd.mkdir(parents=True, exist_ok=True)
    for f in ("reward.txt", "ctrf.json", "diagnostics.json"):
        shutil.copy(V / f"det_{k}" / f, dd / f)
idx = EVI / "README.txt"; s = idx.read_text(encoding="utf-8")
s = s.replace("""validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, reward fault probes,
                        regeneration and isolation checks (final_validation.sh, summarize_final.py)
isolation_check.py      exit-path isolation check (run as root inside the verifier image), including the per-run CPU,
                        memory and disk limits
""", """alternatives_and_runs.txt  five verifier runs on the identical oracle artifact, the reference's errors, the three live
                        correct alternatives and their distance from the reference (compare_runs.py)
determinism/run_1..5    raw reward.txt, ctrf.json and diagnostics.json of those five runs
offline_oracle.txt, fault_probes.txt, regeneration.txt, isolation_check.txt  offline oracle run; reward fault probes and the
                        read-only probe (probe_readonly.py); byte-for-byte regeneration; tests/isolation_check.py on every exit path
synthetic_plots.txt     the text plots and the reference-against-truth table of the README
""").replace("replay_answers.json     stored estimates of the science controls and the correct alternatives on the six hidden files,",
             "replay_answers.json     stored estimates of the negative science controls on the six hidden files (the alternatives run live),").replace(
             "final_validation.sh     the final-version validation in the real images (modes O, A, A2, B)", "final_validation.sh     the final-version validation in the real images (modes build, A, B, C, R)").replace(
             "summarize_final.py      assembles validation.txt from the final_validation.sh logs\n", "")
idx.write_text(s, encoding="utf-8", newline="\n")
for f in EVI.rglob("*"):
    if f.is_file() and f.suffix in (".txt", ".py", ".sh", ".json"):
        assert "abdul" not in f.read_text(encoding="utf-8", errors="replace"), f
print("finished: verifier runs", walls, "alternatives", secs, "ref", ref)
