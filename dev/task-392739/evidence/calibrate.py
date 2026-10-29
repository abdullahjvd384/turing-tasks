"""Tolerance calibration on fresh realisations of every hidden specification (task 392739).

For each hidden spec of tests/generate_data.py and each realisation k (k = 0 is the pre-registered shipped seed,
k >= 1 uses seed + 1000 k), generate the dataset, run a method on it with the submission's command line, and append
{spec, k, seed, method, rho_hat, truth, error, seconds} to the output JSONL. Nothing is selected on the results: every
realisation run is recorded.

usage: python calibrate.py <method: reference|comparator> <out.jsonl> <spec>[,<spec>...] <k>[,<k>...]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True        # never leave __pycache__ inside the task folder
ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-392739"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

PROGRAM = {"reference": TASK / "solution" / "estimate.py",
           "comparator": TASK / "solution" / "evidence" / "comparator.py"}
EXTRA = {}


def run(method, spec_name, k, out_path):
    spec = dict(G.SPECS[spec_name], seed=G.SPECS[spec_name]["seed"] + 1000 * k)
    G.SPECS["_calib"] = spec
    cases, trav, surv, truth, info = G.make("_calib")
    tmp = Path(tempfile.mkdtemp(prefix="calib_"))
    try:
        (tmp / "cases.csv").write_text(cases, newline="\n")
        (tmp / "travel.csv").write_text(trav, newline="\n")
        (tmp / "surveillance.json").write_text(json.dumps(surv))
        t0 = time.time()
        subprocess.run([sys.executable, str(PROGRAM[method]), "--data-dir", str(tmp), "--output", str(tmp / "out.json")]
                       + EXTRA.get(method, []), check=True, cwd=tmp)
        rho = json.loads((tmp / "out.json").read_text())["reproduction_number"]
        rec = {"spec": spec_name, "k": k, "seed": spec["seed"], "method": method, "rho_hat": rho,
               "truth": truth["reproduction_number"], "error": rho - truth["reproduction_number"],
               "seconds": round(time.time() - t0, 1), "detected": info["detected"]}
        with open(out_path, "a", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    method, out = sys.argv[1], sys.argv[2]
    specs, ks = sys.argv[3].split(","), [int(x) for x in sys.argv[4].split(",")]
    for k in ks:
        for s in specs:
            run(method, s, k, out)
