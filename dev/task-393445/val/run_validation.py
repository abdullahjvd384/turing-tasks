"""Step 1 of task 393445: is the specification identified? (PROJECT_LOG section 4)

Fresh realisations (seed offsets 1-3; offset 0 is reserved for the shipped files) of all nine specifications,
fitted by the reference (tasks/task-393445/solution/estimate.py, 400 sweeps) plus a crux-omitted control
(the same estimator with beta held at 0) on offset 1. Jobs run in a process pool (WORKERS processes,
one BLAS thread each); results are appended to results.jsonl as they finish, and a rerun skips finished jobs.

usage: python run_validation.py [WORKERS]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TASK = ROOT / "tasks" / "task-393445"
DATA = Path(os.environ.get("VAL_DATA", r"C:\Users\abdul\AppData\Local\Temp\claude\30f01c148d067216"
                           r"\eb36160f-0eda-4fcf-a968-e5bd440801e6\scratchpad\val_data3"))
OUT = HERE / "results.jsonl"


def jobs():
    # round 3 (lower co-evoked rates): reference only, offsets 1-3; the beta0 control runs later on the
    # shipped files. Earlier rounds: archive_v2/ and results_v1_oldspec.jsonl.
    sys.path.insert(0, str(TASK / "tests"))
    import generate_data as g
    names = list(g.SPECS)
    return [(n, k, "ref") for k in (1, 2, 3) for n in names]


def one(name, off, mode):
    sys.path.insert(0, str(TASK / "tests")); sys.path.insert(0, str(TASK / "solution"))
    import numpy as np
    import generate_data as g
    import estimate as e
    folder = DATA / f"{name.replace('/', '_')}_k{off}"
    if not (folder / "truth.json").exists():
        g.one(name, folder, off)
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    # worker processes are reused and cache the module: set the bound on EVERY job (a beta0 job once left
    # B_BOUNDS = (0, 0) in place for later reference jobs of the same worker; results_contaminated_k2k3.jsonl)
    e.B_BOUNDS = (0.0, 0.0) if mode == "beta0" else (0.0, 0.5)
    fit = e.run(str(folder))
    A = np.asarray(fit["A"]); At = np.asarray(truth["response_matrix"])
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    return {"spec": name, "offset": off, "mode": mode, "sweeps": fit["sweeps"], "seconds": round(fit["seconds"], 1),
            "A_err": round(float(np.abs(A - At).max()), 4),
            "rho_err": round(abs(rho - truth["spectral_radius"]), 4),
            "V": round(fit["V"], 4), "V_true": truth["salience_variance"],
            "V_rel": round((fit["V"] - truth["salience_variance"]) / truth["salience_variance"], 4),
            "beta": round(fit["beta"], 4), "beta_true": truth["latency_exponent"],
            "beta_err": round(fit["beta"] - truth["latency_exponent"], 4),
            "c": [round(x, 2) for x in fit["c"]], "c_true": truth["kernel"]["c"],
            "gamma": [round(x, 3) for x in fit["gamma"]], "n_calls": truth["n_calls"]}


def main(workers):
    DATA.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); done.add((r["spec"], r["offset"], r["mode"]))
    todo = [j for j in jobs() if j not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} jobs, {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, *j): j for j in todo}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
            except Exception as exc:          # keep going; the failure is logged
                r = {"spec": j[0], "offset": j[1], "mode": j[2], "error": repr(exc)}
            with open(OUT, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(r) + "\n")
            print(time.strftime("%H:%M:%S"), json.dumps(r)[:260], flush=True)
    print(f"{time.strftime('%H:%M:%S')} ALL DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
