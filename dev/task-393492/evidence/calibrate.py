"""Calibration and control queue runner.

  python calibrate.py <queue file> <out jsonl>

Each queue line: "<method> <dataset> <k>". k = 0 is the shipped realisation; k >= 1 is a fresh realisation of the
same specification (seed + 1000 k). Methods: reference (solution/estimate.py), comparator
(solution/evidence/comparator.py) and every shortcut of solution/evidence/naive_methods.py. Lines already present in
the output file are skipped (restartable).
"""
import io
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-393492"))
sys.path.insert(0, os.path.join(TASK, "tests"))
sys.path.insert(0, os.path.join(TASK, "solution"))
sys.path.insert(0, os.path.join(TASK, "solution", "evidence"))
import numpy as np  # noqa: E402
import generate_data as G  # noqa: E402


def dataset(name, k):
    spec = G.SPECS[name]
    csv, net, truth, info = G.make(name, seed=spec["seed"] + 1000 * k)
    d = tempfile.mkdtemp(prefix=f"cal_{name}_{k}_")
    open(os.path.join(d, "catalog.csv"), "w", newline="\n").write(csv)
    open(os.path.join(d, "network.json"), "w", newline="\n").write(json.dumps(net))
    return d, truth, info


def run(method, d):
    if method == "reference":
        import estimate as E
        cat = np.loadtxt(os.path.join(d, "catalog.csv"), delimiter=",", skiprows=1, ndmin=2)
        net = json.load(open(os.path.join(d, "network.json")))
        n, f, _ = E.estimate(cat[:, 0], cat[:, 1], net["days"], net["triggering_magnitude"], net["recording_magnitude"])
        return n, f
    if method == "comparator":
        import comparator as C
        cat = np.loadtxt(os.path.join(d, "catalog.csv"), delimiter=",", skiprows=1, ndmin=2)
        net = json.load(open(os.path.join(d, "network.json")))
        n, f, _ = C.corrected(cat[:, 0], cat[:, 1], net["days"], net["triggering_magnitude"], net["recording_magnitude"])
        return n, f
    import naive_methods as N
    return N.METHODS[method](d)


def main(queue, out):
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done.add((r["method"], r["dataset"], r["k"]))
    for line in open(queue):
        if not line.strip():
            continue
        method, name, k = line.split()
        k = int(k)
        if (method, name, k) in done:
            continue
        d, truth, info = dataset(name, k)
        t0 = time.time()
        n, f = run(method, d)
        rec = dict(method=method, dataset=name, k=k, branching_ratio=float(n), background_fraction=float(f),
                   truth_n=truth["branching_ratio"], truth_f=truth["background_fraction"],
                   err_n=float(n) - truth["branching_ratio"], err_f=float(f) - truth["background_fraction"],
                   recorded=info["recorded"], seconds=round(time.time() - t0, 1))
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
