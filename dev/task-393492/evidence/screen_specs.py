"""Design screen for a replacement hidden_5 specification (no estimator of the correct class involved): fit the
naive ETAS shortcut and the 300-day smoother (the shortcuts closest to the truth) on fresh realisations of each
candidate specification, k = 1, 2 (seed + 1000 k), never on the shipped seed.

  python screen_specs.py <out jsonl>
"""
import json
import os
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-393492"))
sys.path.insert(0, os.path.join(TASK, "tests"))
sys.path.insert(0, os.path.join(TASK, "solution"))
sys.path.insert(0, os.path.join(TASK, "solution", "evidence"))
import generate_data as G  # noqa: E402
import naive_methods as N  # noqa: E402

CANDIDATES = {
    "D": dict(seed=655, b=1.00, alpha=0.40, n=0.80, c=0.004, p=1.20, mr=2.5, rec=7000),
    "E": dict(seed=665, b=1.00, alpha=0.45, n=0.80, c=0.003, p=1.20, mr=2.6, rec=7000),
    "F": dict(seed=675, b=0.95, alpha=0.40, n=0.80, c=0.003, p=1.22, mr=2.45, rec=7000),
    "G": dict(seed=685, b=1.05, alpha=0.35, n=0.80, c=0.004, p=1.18, mr=2.4, rec=7000),
}

out = sys.argv[1]
for name, spec in CANDIDATES.items():
    G.SPECS["cand_" + name] = spec
    for k in (1, 2):
        csv, net, truth, info = G.make("cand_" + name, seed=spec["seed"] + 1000 * k)
        d = tempfile.mkdtemp(prefix=f"scr_{name}_{k}_")
        open(os.path.join(d, "catalog.csv"), "w", newline="\n").write(csv)
        open(os.path.join(d, "network.json"), "w", newline="\n").write(json.dumps(net))
        for method in ("naive_etas",):
            n, f = N.METHODS[method](d)
            rec = dict(candidate=name, k=k, method=method, err_n=float(n) - truth["branching_ratio"],
                       err_f=float(f) - truth["background_fraction"], truth_f=truth["background_fraction"],
                       recorded=info["recorded"])
            with open(out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
