"""Compute the science controls (and the reference's answers for the exploit controls) once on the six shipped hidden
files; graded later by the real verifier by replay (run_controls.py). Run with the repo .venv (numba needed).

usage: .venv/Scripts/python.exe run_science_controls.py <control> <hidden_k,...>
       .venv/Scripts/python.exe run_science_controls.py merge
controls: oracle inar smoother_inar_w5 smoother_inar_w15 nolevel session_level jitter381730 smoother_w2 smoother_w6
One JSON file per (control, file) in evidence/science_parts/; `merge` writes evidence/replay_answers.json and
evidence/oracle_answers.json, keyed by the file's total recorded errors (field n_trades).
"""
import json
import os
import subprocess
import sys
import tempfile
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TASK = os.path.join(REPO, "tasks", "task-404499")
EVID = os.path.join(HERE, "evidence")
PARTS = os.path.join(EVID, "science_parts")
sys.path.insert(0, os.path.join(TASK, "solution"))
sys.path.insert(0, os.path.join(TASK, "solution", "evidence"))
import estimate as R  # noqa: E402
import shortcuts as SC  # noqa: E402

EST381730 = os.path.join(REPO, "tasks", "task-381730", "solution", "estimate.py")
JITTER_SEED = 20261109


def load(ds):
    path = os.path.join(TASK, "tests", "data", ds, "hidden_bars.csv")
    counts, mask = R.read_bars(path)
    return counts, mask, int(counts.sum())


def run(control, ds):
    counts, mask, n = load(ds)
    k = int(ds.split("_")[1])
    t0 = time.time()
    diag = None
    if control == "oracle":
        out, diag = R.estimate(counts, mask, t0 + R.TIME_GUARD)     # exactly the shipped code path
    elif control == "inar":
        out = SC.inar(counts, mask)
    elif control.startswith("smoother_inar_w"):
        out = SC.smoother_inar(counts, mask, float(control.rsplit("w", 1)[1]))
    elif control == "nolevel":
        out = SC.reference_variant(counts, mask, SC.NoLevelProblem, time.time() + 1e9)
    elif control == "session_level":
        out = SC.reference_variant(counts, mask, SC.SessionLevelProblem, time.time() + 1e9)
    elif control == "jitter381730":
        with tempfile.TemporaryDirectory() as td:
            SC.write_jittered_events(counts, mask, td, np.random.default_rng(JITTER_SEED + k))
            o = os.path.join(td, "out.json")
            subprocess.run([sys.executable, EST381730, "--data-dir", td, "--output", o], check=True,
                           stdout=subprocess.DEVNULL, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            out = json.load(open(o))
    elif control.startswith("smoother_w"):
        import smoother_core as S
        width_min = float(control[len("smoother_w"):])
        smooth = width_min / 2.0                     # the smoother's width unit is its 120-s bin
        S.demand_diagnostic = lambda *a, **kw: (2.0, float(smooth), (0.0, 0.0))
        with tempfile.TemporaryDirectory() as td:
            SC.write_jittered_events(counts, mask, td, np.random.default_rng(JITTER_SEED + k),
                                     names=("errors.csv", "nights.csv", "outages.csv"), type_col="type",
                                     session_cols=("session", "start", "end"))
            out, _ = S.run(td)
    else:
        raise SystemExit(f"unknown control {control}")
    rec = dict(control=control, dataset=ds, n_trades=n, seconds=round(time.time() - t0, 1),
               branching_matrix=np.asarray(out["branching_matrix"], float).tolist(),
               endogenous_fraction=np.asarray(out["endogenous_fraction"], float).tolist(), diag=diag)
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, f"{control}__{ds}.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print(f"{control} {ds} {rec['seconds']}s", flush=True)


def merge():
    replay, oracle = {}, {}
    for f in sorted(os.listdir(PARTS)):
        rec = json.load(open(os.path.join(PARTS, f)))
        val = {"branching_matrix": rec["branching_matrix"], "endogenous_fraction": rec["endogenous_fraction"],
               "dataset": rec["dataset"], "seconds": rec["seconds"]}
        if rec["control"] == "oracle":
            oracle[str(rec["n_trades"])] = val
        else:
            replay.setdefault(rec["control"], {})[str(rec["n_trades"])] = val
    for name, tab in (("replay_answers.json", replay), ("oracle_answers.json", oracle)):
        with open(os.path.join(EVID, name), "w", encoding="utf-8") as fh:
            json.dump(tab, fh, indent=1)
    print({k: len(v) for k, v in replay.items()}, "oracle", len(oracle))


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        for ds in sys.argv[2].split(","):
            run(sys.argv[1], ds)
