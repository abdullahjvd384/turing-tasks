"""Run a blind trial's program (and optionally the reference) on fresh replicates of the hidden
parameter sets: the "test cheaply first" step of docs/HARDENING_PRINCIPLES.md.

usage: python trial_regrade.py <program estimate.py> <out.jsonl> <rep_from> <rep_to> [ref] [spec ...]
Seeds: 9,500,000 + 1000 * index of the spec + replicate (not the calibration seeds).
"""
import importlib.util
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "provenance"))
import generate_data as GD  # noqa: E402

if os.environ.get("EXTRA_SPECS"):                      # candidate structures (lever tests), appended
    sys.path.insert(0, str(HERE))                      # after the shipped specs so their indices stay
    for _m in os.environ["EXTRA_SPECS"].split(","):   # (comma list of modules, in this order)
        GD.SPECS.update(importlib.import_module(_m).SPECS)

TRIAL_PY = "C:/Users/abdul/selpub_trials/venv/Scripts/python.exe"
TMP_ROOT = ROOT / ".calib_tmp" / "regrade_tmp"       # %TEMP% is wiped periodically on this machine
TMP_ROOT.mkdir(parents=True, exist_ok=True)


def job(args):
    prog, name, rep, with_ref = args
    seed = 9_500_000 + 1000 * list(GD.SPECS).index(name) + rep
    row = dict(spec=name, rep=rep, seed=seed, truth=GD.truth(GD.SPECS[name])["mean_effect"])
    with tempfile.TemporaryDirectory(dir=TMP_ROOT) as td:
        GD.write_dataset(Path(td), GD.SPECS[name], seed)
        t0 = time.time()
        out = Path(td) / "out.json"
        try:
            subprocess.run([TRIAL_PY, prog, "--data-dir", td, "--output", str(out)], timeout=900,
                           capture_output=True, env={"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                                                     "SYSTEMROOT": "C:/Windows", "PATH": ""})
            row["trial"] = json.loads(out.read_text())["mean_effect"]
        except Exception as ex:                                # recorded
            row["trial"] = None; row["trial_error"] = repr(ex)[:200]
        row["trial_sec"] = round(time.time() - t0, 1)
        if with_ref:
            spec = importlib.util.spec_from_file_location("oracle_core", ROOT / "tasks/task-381775/solution/estimate.py")
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            y, s = m.read_studies(td)
            t0 = time.time()
            row["ref"] = m.estimate(y, s)[0]
            row["ref_sec"] = round(time.time() - t0, 1)
    return row


if __name__ == "__main__":
    prog, out = sys.argv[1], sys.argv[2]
    r0, r1 = int(sys.argv[3]), int(sys.argv[4])
    rest = sys.argv[5:]
    with_ref = "ref" in rest
    specs = [a for a in rest if a != "ref"] or [k for k in GD.SPECS if k.startswith("hidden_")]
    done = set()                                       # finished (spec, rep) pairs are skipped
    if Path(out).exists():
        for line in Path(out).read_text(encoding="utf-8").splitlines():
            r = json.loads(line); done.add((r["spec"], r["rep"]))
    jobs = [(prog, s, r, with_ref) for r in range(r0, r1) for s in specs if (s, r) not in done]
    print(f"{len(jobs)} jobs ({len(done)} already done)", flush=True)
    with mp.Pool(int(os.environ.get("REGRADE_PROCS", "3"))) as pool, open(out, "a", encoding="utf-8", newline="\n") as fh:
        for row in pool.imap_unordered(job, jobs):
            fh.write(json.dumps(row) + "\n"); fh.flush()
            e = lambda k: "%+.3f" % (row[k] - row["truth"]) if row.get(k) is not None else "fail"
            print(row["spec"], row["rep"], "trial", e("trial"), "(%.0fs)" % row["trial_sec"],
                  ("ref " + e("ref") + " (%.0fs)" % row["ref_sec"]) if with_ref else "", flush=True)
