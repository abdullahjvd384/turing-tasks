"""Calibration / control runner: python run_method.py METHOD SPEC K [--out results.jsonl]

SPEC: dev/dataset_1 ... hidden/dataset_6. K: seed offset (seed + 1000 K); K = 0 is the shipped file
(used from the task folder), K >= 1 a fresh replicate written to data/<spec>_k<K>/.
METHOD: reference | nomh | comparator | any key in METHODS. Writes one JSON line with the errors.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-392708"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as g  # noqa: E402

PY = sys.executable
METHODS = {
    "reference": [str(TASK / "solution" / "estimate.py")],
    "nomh": [str(ROOT / "dev" / "task-392708" / "alt" / "nomh_variant.py")],
    "ar_level": [str(TASK / "solution" / "evidence" / "ar_level_variant.py")],
    "independent": [str(TASK / "solution" / "evidence" / "comparator.py")],
    "independent_mh": [str(ROOT / "dev" / "task-392708" / "alt" / "comparator_mh.py")],
}
HERE = Path(__file__).resolve().parent


def data_dir(spec, k):
    kind, ds = spec.split("/")
    if k == 0:
        if kind == "dev":
            return TASK / "environment" / "data" / ds, json.load(open(ROOT / "dev/task-392708/gen/dev_truth.json"))[ds]
        h = ds.replace("dataset_", "hidden_")
        d = HERE / "data" / f"{h}_k0"
        if not (d / "calls.csv").exists():   # hidden files are prefixed; copy under plain names
            d.mkdir(parents=True, exist_ok=True)
            for f in ("calls", "segments", "storage"):
                (d / f"{f}.csv").write_bytes((TASK / "tests" / "data" / h / f"hidden_{f}.csv").read_bytes())
        return d, json.load(open(TASK / "tests" / "data" / "ground_truth.json"))[h]
    d = HERE / "data" / f"{spec.replace('/', '_')}_k{k}"
    if not (d / "truth.json").exists():
        g.run_one(spec, d, k)
    return d, json.load(open(d / "truth.json"))


def main():
    a = sys.argv[1:]
    out = HERE / "results.jsonl"
    if "--out" in a:
        i = a.index("--out"); out = Path(a[i + 1]); del a[i:i + 2]
    method, spec, k = a[0], a[1], int(a[2])
    d, tr = data_dir(spec, k)
    res = HERE / "out" / f"{method}_{spec.replace('/', '_')}_k{k}.json"
    res.parent.mkdir(exist_ok=True)
    t0 = time.time()
    p = subprocess.run([PY] + METHODS[method] + ["--data-dir", str(d), "--output", str(res)],
                       capture_output=True, text=True)
    secs = time.time() - t0
    rec = dict(method=method, spec=spec, k=k, secs=round(secs, 1), rc=p.returncode)
    if p.returncode == 0:
        est = json.load(open(res))
        A = np.asarray(est["response_matrix"]); At = np.asarray(tr["response_matrix"])
        rho = float(max(abs(np.linalg.eigvals(A))))
        f = np.asarray(est["response_fraction"]); ft = np.asarray(tr["response_fraction"])
        rec.update(errA=float(np.abs(A - At).max()), errRho=rho - tr["spectral_radius"],
                   errF=(f - ft).round(4).tolist(), errFmax=float(np.abs(f - ft).max()))
    else:
        rec["stderr"] = p.stderr[-1500:]
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
