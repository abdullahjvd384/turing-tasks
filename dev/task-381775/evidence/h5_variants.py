"""hidden_5 is the most uncertain hidden spec (one road, strong road effect: the reference's site_mean error
has sd 0.085 over replicates, about twice any other spec). Candidate replacements that keep the sample size
inside the disclosed range, each fitted with the reference on the same calibration seeds as the base spec
(same field; rows appended to h5_variants.jsonl, resumable).

usage: python h5_variants.py VARIANT REP[,REP...]
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance"))
sys.path.insert(0, str(HERE))
import generate_data as G  # noqa: E402
import estimators as V  # noqa: E402

OUT = HERE / "h5_variants.jsonl"
VARIANTS = {
    "roads2": dict(nroads=2),
    "n1800": dict(n_target=1800),
    "gamma045": dict(gamma=-0.45),
    "roads2_n1800": dict(nroads=2, n_target=1800),
}


class _CpuClock:                       # the reference's search budget in CPU seconds (see calibrate.py)
    time = staticmethod(time.process_time)


V.E.time = _CpuClock

if __name__ == "__main__":
    var, reps = sys.argv[1], [int(r) for r in sys.argv[2].split(",")]
    done = {(r["variant"], r["rep"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    for rep in reps:
        if (var, rep) in done:
            continue
        spec = dict(G.SPECS["hidden/hidden_5"], **VARIANTS[var])
        spec["seed"] = [spec["seed"], 60000 + rep]
        sim = G.simulate(spec)
        t0, c0 = time.time(), time.process_time()
        out = V.reference(sim["x"], sim["y"], sim["val"], sim["roads"], sim["level"])
        row = dict(variant=var, rep=rep, n=int(sim["x"].size), sec=round(time.time() - t0, 1),
                   cpu=round(time.process_time() - c0, 1), true_mean=sim["truth"], true_exceed=sim["exceed"],
                   err_mean=out["site_mean"] - sim["truth"], err_exceed=out["exceed_frac"] - sim["exceed"])
        with open(OUT, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
