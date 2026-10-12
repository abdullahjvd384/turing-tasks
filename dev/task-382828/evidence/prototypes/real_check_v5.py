"""Run estimators on the shipped v5 surveys (hidden or development) and print the errors of every
scored quantity. Estimators: variant names (variants.py) and the v4 blind-trial programs quick4 /
careful4, whose fitted scatter models are evaluated at the three graded line widths.

usage: python real_check_v5.py hidden|dev <survey,survey,...|all> <estimator,...> [out.jsonl]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proto_v6 as P6  # noqa: E402

ROOT = HERE.parents[3]
TASK = ROOT / "tasks" / "task-382828"
P6.GRID = (2.35, 2.55, 2.75)


def main():
    which, names, ests = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    out = open(sys.argv[4], "a") if len(sys.argv) > 4 else None
    if which == "hidden":
        truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())
        files = lambda s: (TASK / "tests/data" / s / "hidden_galaxies.csv", TASK / "tests/data" / s / "hidden_survey.json")
    else:
        truth = json.loads((ROOT / "dev/task-382828/provenance/dev_truth.json").read_text())
        files = lambda s: (TASK / "environment/data" / s / "galaxies.csv", TASK / "environment/data" / s / "survey.json")
    mods = {}
    for s in (sorted(truth) if names == "all" else names.split(",")):
        g, m = files(s)
        gal = pd.read_csv(g); meta = json.loads(m.read_text())
        t = truth[s]
        print(f"== {s} n {len(gal)} truth q {np.round(t['scatter_quantiles'], 2).tolist()}", flush=True)
        for e in ests:
            t0 = time.time()
            try:
                a, b, q = P6.fit(e, gal, meta, mods)
            except Exception as exc:
                print(f"   {e:16s} ERROR {exc!r}"[:160], flush=True); continue
            eq = np.array(q) - np.array(t["scatter_quantiles"])
            row = dict(survey=s, est=e, err_zp=a - t["zero_point"], err_slope=b - t["slope"], err_q=eq.round(4).tolist(),
                       max_err_q=float(np.abs(eq).max()), sec=round(time.time() - t0, 1))
            print(f"   {e:16s} zp {row['err_zp']:+.4f} slope {row['err_slope']:+.3f} | q "
                  + " ".join(f"{x:+.3f}" for x in eq.ravel()) + f" | max {row['max_err_q']:.3f} | {row['sec']:.0f}s", flush=True)
            if out:
                out.write(json.dumps(row) + "\n"); out.flush()


if __name__ == "__main__":
    main()
