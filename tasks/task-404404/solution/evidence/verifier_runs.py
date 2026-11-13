"""Repeated verifier runs of task 404404 on ONE artifact (the /root/estimator collected by offline_oracle.py), graded
by the real verifier image exactly as run_controls.py grades a control (docker create / cp / start, no bind mounts,
2 CPUs, 4096 MB, no network). The runs are sequential; for two streams side by side start two invocations with
disjoint --cpuset values and different run names.

usage: python verifier_runs.py <task_dir> <artifact_dir> <out_dir> RUN_NAME [RUN_NAME ...] [--cpuset 0-1]
                               [--image TAG] [--summary FILE]
  --cpuset   docker --cpuset-cpus of these runs (env CPUSET); the verifier pins every run to the first two CPUs it
             may use, so two invocations in parallel must not share CPUs
  --image    verifier image (env VERIFIER_IMAGE; default signed404404-verifier:local)
  --summary  summary text file (default <out_dir>/verifier_runs.txt)
Writes <out_dir>/<RUN_NAME>/{result.json, diagnostics.json, ctrf.json, reward.txt, pytest_stdout.txt} and the summary
over every run directory present in <out_dir> (so the runs of two parallel invocations are compared together when
the second one finishes): reward, CTRF pass counts, sha256 of diagnostics.json, the worst absolute error of each
output key over the 6 hidden datasets, and whether rewards, CTRF outcomes and diagnostics.json are identical.
Exit 0 only if every run has reward 1 and all are identical.
Git Bash on Windows: export MSYS_NO_PATHCONV=1 first.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_controls as RC  # noqa: E402

ERR_KEYS = ("same_side_response_max", "opposite_side_response_max", "imbalance_reflexivity",
            "endogenous_fraction_max", "misclassified_fraction_max")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else "missing"


def summary(out, artifact):
    runs = sorted(d for d in out.iterdir() if d.is_dir() and (d / "result.json").exists())
    L = [f"Verifier runs on one artifact: {artifact}",
         f"{sha(artifact / 'estimate.py')} *artifact/estimate.py", ""]
    rewards, outcomes, diags, problems = {}, {}, {}, []
    for d in runs:
        r = json.loads((d / "result.json").read_text())
        rewards[d.name], outcomes[d.name] = r["reward"], r.get("ctrf_outcomes", {})
        diags[d.name] = sha(d / "diagnostics.json")
        n_pass = sum(1 for s in outcomes[d.name].values() if s == "passed")
        worst = "n/a"
        try:
            dg = json.loads((d / "diagnostics.json").read_text())
            worst = " / ".join(f"{max(v['abs_error'][k] for v in dg.values() if 'abs_error' in v):.4f}"
                               for k in ERR_KEYS)
            if len(dg) != RC.N_HIDDEN:
                problems.append(f"{d.name}: diagnostics.json has {len(dg)} datasets, not {RC.N_HIDDEN}")
        except (OSError, ValueError, KeyError):
            problems.append(f"{d.name}: diagnostics.json unreadable or incomplete")
        L.append(f"{d.name}: reward {r['reward']}, docker exit {r.get('docker_exit')}, {r['seconds']} s, cpus "
                 f"{r.get('cpuset') or 'any'}, CTRF {n_pass}/{r.get('ctrf_records')} passed "
                 f"({r.get('ctrf_records_unique')} unique records), reward.json present: "
                 f"{'yes' if r.get('reward_json_present') else 'no'}")
        L.append(f"    diagnostics.json sha256 {diags[d.name]}")
        L.append(f"    worst abs error over the hidden datasets ({' / '.join(ERR_KEYS)}): {worst}")
        if r["reward"] != "1":
            problems.append(f"{d.name}: reward {r['reward']}")
        if r.get("reward_json_present"):
            problems.append(f"{d.name}: reward.json present")
    same = (len(set(rewards.values())) == 1 and len(set(diags.values())) == 1
            and len({json.dumps(o, sort_keys=True) for o in outcomes.values()}) == 1)
    if not runs:
        problems.append("no runs")
    elif not same:
        problems.append("runs differ (reward, CTRF outcomes or diagnostics.json)")
    L += ["", f"{len(runs)} runs; rewards {sorted(set(rewards.values()))}; diagnostics.json sha256 distinct: "
              f"{len(set(diags.values()))}; CTRF outcomes identical: "
              f"{len({json.dumps(o, sort_keys=True) for o in outcomes.values()}) == 1}",
          "ALL IDENTICAL, REWARD 1" if not problems else "PROBLEMS: " + "; ".join(problems)]
    return L, not problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("artifact_dir")
    ap.add_argument("out_dir")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cpuset", default=os.environ.get("CPUSET"))
    ap.add_argument("--image", default=RC.IMAGE)
    ap.add_argument("--summary", default=None)
    a = ap.parse_args()
    RC.TASK = Path(a.task_dir).resolve()
    artifact, out = Path(a.artifact_dir).resolve(), Path(a.out_dir).resolve()
    if not (artifact / "estimate.py").is_file():
        sys.exit(f"{artifact} has no estimate.py")
    info = RC.image_info(a.image)
    if info is None:
        sys.exit(f"verifier image {a.image} not found")
    print(f"verifier image {a.image}: {info}", flush=True)
    for run in a.runs:
        logs = Path(tempfile.mkdtemp(prefix=f"signed404404_{run}_"))
        r = RC.grade(artifact, logs, f"det_{run}", a.cpuset or None, a.image)
        keep = out / run
        if keep.exists():
            shutil.rmtree(keep)
        keep.mkdir(parents=True)
        for f in ("diagnostics.json", "ctrf.json", "reward.txt", "pytest_stdout.txt"):
            if (logs / f).exists():
                shutil.copy(logs / f, keep / f)
        (keep / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
        print(run, json.dumps({k: r[k] for k in ("reward", "seconds", "n_passed", "n_failed", "ctrf_records",
                                                 "ctrf_records_unique", "docker_exit", "reward_json_present",
                                                 "cpuset")}), "diagnostics", sha(keep / "diagnostics.json"),
              flush=True)
        shutil.rmtree(logs, ignore_errors=True)
    L, ok = summary(out, artifact)
    Path(a.summary or out / "verifier_runs.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
