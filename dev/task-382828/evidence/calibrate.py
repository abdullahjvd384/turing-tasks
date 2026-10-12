"""Monte Carlo calibration: re-simulate every hidden parameter set with fresh seeds and fit the
estimator variants. Resumable (skips finished (spec, rep, variant) rows). Each row holds the
estimates and their errors against the generating values: zero-point, slope and the scatter
quantiles (err_q: rows eta = 2.35, 2.55, 2.75; columns 10th, 90th percentile).

usage: python calibrate.py <out.jsonl> <rep_start> <rep_stop> [variant,variant,...] [spec,spec,...]
       python calibrate.py <out.jsonl> real real [variant,variant,...] [spec,spec,...]
The variant list "grid" stands for the 54 crux-free combinations of variants.GRID. With "real" the
fits use the shipped hidden surveys (tests/data) instead of fresh simulations (rep = "real").
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance"))
sys.path.insert(0, str(HERE))
import generate_data as GD  # noqa: E402
import variants as V  # noqa: E402

REAL = HERE.parents[2] / "tasks" / "task-382828" / "tests" / "data"


def main():
    out = Path(sys.argv[1])
    reps = ["real"] if sys.argv[2] == "real" else range(int(sys.argv[2]), int(sys.argv[3]))
    names = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else list(V.VARIANTS)
    if names == ["grid"]:
        names = list(V.GRID)
    specs = sys.argv[5].split(",") if len(sys.argv) > 5 else list(GD.HIDDEN)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line); done.add((d["spec"], d["rep"], d["variant"]))
    for rep in reps:
        for spec in specs:
            S = GD.HIDDEN[spec]
            todo = [v for v in names if (spec, rep, v) not in done]
            if not todo:
                continue
            if rep == "real":
                gal = pd.read_csv(REAL / spec / "hidden_galaxies.csv")
                meta = json.loads((REAL / spec / "hidden_survey.json").read_text())
            else:
                g = GD.simulate(S, seed=S["seed"] + 7919 * (rep + 1))
                gal = pd.DataFrame({k: g[k] for k in ("cz", "mag", "mag_err", "logw", "logw_err")})
                meta = GD.survey_meta(S)
            tq = GD.scatter_quantiles(S)
            for v in todo:
                t = time.time()
                a, b, q, nit, msg = V.fit_variant(gal, meta, v)
                eq = [[q[i][j] - tq[i][j] for j in range(2)] for i in range(len(tq))]
                row = dict(spec=spec, rep=rep, variant=v, zero_point=a, slope=b, scatter_quantiles=q,
                           err_zp=a - S["a"], err_slope=b - S["b"], err_q=eq,
                           max_err_q=max(abs(e) for r in eq for e in r),
                           nit=nit, sec=round(time.time() - t, 1), msg=msg[:60])
                with out.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
