"""Design experiment (task 393413): re-simulate hidden parameter sets with spec overrides and fit.

usage: python variant.py <task_dir> <out.jsonl> <tag> <methods,comma> <specs,comma> <rep> [n_procs]
       VARIANT='{"poll": [20, 80]}'   (JSON overrides applied to every spec; {"hidden/dataset_2": {...}} per spec)
       methods: "impute" (reference), "<labels>/<times>" (e.g. drop/impute), or "mmpp"
rep -1 = the spec's own seed (the shipped hidden data if no override changes the simulation).
"""
import json
import os
import shutil
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TASK = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TASK / "solution"))
sys.path.insert(0, str(TASK / "tests"))
OVR = json.loads(os.environ.get("VARIANT", "{}"))


def job(arg):
    name, method, rep, tag = arg
    import estimate as E
    import generate_data as G
    spec = dict(G.SPECS[name]); spec.update(OVR.get(name, {}) if name in OVR else {k: v for k, v in OVR.items() if not k.startswith("hidden/")})
    seed = spec["seed"] if rep < 0 else 1_000_003 * (rep + 1) + spec["seed"]
    sim = G.simulate(spec, np.random.default_rng(seed))
    truth = G.truth_record(spec, sim)
    tmp = Path(tempfile.mkdtemp(prefix="var_"))
    try:
        G.write_dataset(tmp, sim)
        t0 = time.time()
        if method == "mmpp":
            sys.path.insert(0, str(TASK / "solution" / "evidence"))
            import mmpp_comparator as M
            A_hat, f_hat = M.fit_mmpp(str(tmp))
        else:
            labels, times = (method.split("/") + ["impute"])[:2] if "/" in method else ("impute", method)
            r = E.estimate(str(tmp), labels=labels, times=times)
            A_hat, f_hat = r["branching_matrix"], r["endogenous_fraction"]
        A_hat = np.asarray(A_hat, float); A = np.asarray(truth["branching_matrix"])
        return {"tag": tag, "spec": name, "rep": rep, "method": method, "sec": round(time.time() - t0, 1),
                "n": truth["n_recorded"], "maxA": float(np.abs(A_hat - A).max()),
                "rho": float(np.max(np.abs(np.linalg.eigvals(A_hat))) - truth["spectral_radius"]),
                "maxf": float(np.abs(np.asarray(f_hat) - truth["endogenous_fraction"]).max()),
                "A_hat": np.round(A_hat, 3).tolist(), "f_hat": np.round(f_hat, 3).tolist(),
                "f_true": np.round(truth["endogenous_fraction"], 3).tolist(), "ovr": OVR}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    out, tag = Path(sys.argv[2]), sys.argv[3]
    methods, specs, rep = sys.argv[4].split(","), sys.argv[5].split(","), int(sys.argv[6])
    nproc = int(sys.argv[7]) if len(sys.argv) > 7 else 3
    jobs = [(s, m, rep, tag) for m in methods for s in specs]
    with Pool(nproc) as pool, open(out, "a") as fh:
        for r in pool.imap_unordered(job, jobs):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"{tag} {r['spec']} rep{r['rep']} {r['method']:14s} n={r['n']} maxA={r['maxA']:.3f} rho={r['rho']:+.3f} maxf={r['maxf']:.3f} {r['sec']}s", flush=True)
