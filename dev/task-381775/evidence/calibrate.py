"""Monte Carlo calibration: every hidden site spec re-simulated with fresh seeds; estimators fitted to
each replicate; rows appended to calibration_runs.jsonl (resumable).

usage: python calibrate.py REP0 REP1 EST[,EST...] [SPEC[,SPEC...]]
       EST = estimator names from estimators.py, or 'cheap'; SPEC = hidden_1 ... (default: all six)

The reference stops its hyperparameter search after a 360 s budget. Here that budget is counted in CPU
seconds of the process (single-threaded BLAS), so a replicate does not depend on how loaded the calibration
machine is; at grading the run has its own CPUs and wall-clock time equals CPU time.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance"))
sys.path.insert(0, str(HERE))
import generate_data as G  # noqa: E402
import estimators as V  # noqa: E402

OUT = HERE / "calibration_runs.jsonl"
HIDDEN = [k for k in G.SPECS if k.startswith("hidden/")]


class _CpuClock:
    time = staticmethod(time.process_time)


V.E.time = _CpuClock


def main(r0, r1, ests, specs=HIDDEN):
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["spec"], r["rep"], r["est"]))
    for rep in range(r0, r1):
        for name in specs:
            todo = [e for e in ests if (name, rep, e) not in done]
            if not todo:
                continue
            spec = dict(G.SPECS[name])
            spec["seed"] = [spec["seed"], 60000 + rep]          # fresh seeds, never the shipped ones
            sim = G.simulate(spec)
            for e in todo:
                t0 = time.time()
                try:
                    out = V.ESTIMATORS[e](sim["x"], sim["y"], sim["val"], sim["roads"], sim["level"])
                except Exception:  # noqa: BLE001
                    out = {"site_mean": float("nan"), "exceed_frac": float("nan")}
                row = dict(spec=name, rep=rep, est=e, n=int(sim["x"].size), sec=round(time.time() - t0, 1),
                           true_mean=sim["truth"], true_exceed=sim["exceed"], level=sim["level"],
                           site_mean=out["site_mean"], exceed_frac=out["exceed_frac"],
                           err_mean=out["site_mean"] - sim["truth"], err_exceed=out["exceed_frac"] - sim["exceed"])
                with open(OUT, "a") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    r0, r1 = int(sys.argv[1]), int(sys.argv[2])
    ests = list(V.CHEAP) if sys.argv[3] == "cheap" else sys.argv[3].split(",")
    main(r0, r1, ests, [f"hidden/{k}" for k in sys.argv[4].split(",")] if len(sys.argv) > 4 else HIDDEN)
