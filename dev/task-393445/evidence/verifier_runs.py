"""Verifier runs on ONE artifact (the /root/estimator collected from the offline oracle run, oracle_offline.py),
graded by the real verifier image exactly as run_controls.py grades a control (docker create / cp / start, no bind
mounts, 2 CPUs, 4096 MB, no network). The runs of one call are sequential (one container at a time).

usage: python verifier_runs.py <artifact_dir> <out_dir> RUN [RUN ...]       (RUN: 1 2 3 4 5)
Writes <out_dir>/det_<RUN>/{result.json, diagnostics.json, ctrf.json, reward.txt, pytest_stdout.txt} and appends one
line per run to <out_dir>/determinism.log. compare_runs.py compares the five runs.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_controls as RC  # noqa: E402


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    artifact, out, runs = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:]
    if not (artifact / "estimate.py").is_file():
        sys.exit(f"no estimate.py in {artifact}: run oracle_offline.py first")
    out.mkdir(parents=True, exist_ok=True)
    art_sha = hashlib.sha256((artifact / "estimate.py").read_bytes()).hexdigest()
    for run in runs:
        tmp = RC.WORK / f"det_{run}_logs"
        if tmp.exists():
            shutil.rmtree(tmp)
        r = RC.grade(artifact, tmp, "oracle")
        r["artifact_estimate_sha256"] = art_sha
        keep = out / f"det_{run}"
        if keep.exists():
            shutil.rmtree(keep)
        keep.mkdir(parents=True)
        for f in ("diagnostics.json", "ctrf.json", "reward.txt", "pytest_stdout.txt"):
            if (tmp / f).exists():
                shutil.copy(tmp / f, keep / f)
        (keep / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
        diag = keep / "diagnostics.json"
        dsha = hashlib.sha256(diag.read_bytes()).hexdigest()[:16] if diag.exists() else "missing"
        line = (f"verifier run {run}: reward {r['reward']}, docker exit {r['docker_exit']}, {r['seconds']} s, "
                f"{r['n_passed']} passed / {r['n_failed']} failed, CTRF records {r['ctrf_records']} "
                f"({r['ctrf_records_unique']} distinct), reward.json present: {r['reward_json_present']}, "
                f"host timeout: {r['host_timeout']}, sha256(diagnostics.json) {dsha}")
        print(line, flush=True)
        with open(out / "determinism.log", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
