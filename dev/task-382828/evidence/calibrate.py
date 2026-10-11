"""Monte Carlo calibration: re-simulate every hidden parameter set with fresh seeds and fit the
estimator variants. Resumable (skips finished (spec, rep, variant) rows).

usage: python calibrate.py <out.jsonl> <rep_start> <rep_stop> [variant,variant,...] [spec,spec,...]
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


def main():
    out = Path(sys.argv[1]); r0, r1 = int(sys.argv[2]), int(sys.argv[3])
    names = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else list(V.VARIANTS)
    specs = sys.argv[5].split(",") if len(sys.argv) > 5 else list(GD.HIDDEN)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line); done.add((d["spec"], d["rep"], d["variant"]))
    for rep in range(r0, r1):
        for spec in specs:
            S = GD.HIDDEN[spec]
            todo = [v for v in names if (spec, rep, v) not in done]
            if not todo:
                continue
            g = GD.simulate(S, seed=S["seed"] + 7919 * (rep + 1))
            gal = pd.DataFrame({k: g[k] for k in ("cz", "mag", "mag_err", "logw", "logw_err")})
            meta = GD.survey_meta(S)
            for v in todo:
                t = time.time()
                a, b, nit, msg = V.fit_variant(gal, meta, v)
                row = dict(spec=spec, rep=rep, variant=v, zero_point=a, slope=b,
                           err_zp=a - S["a"], err_slope=b - S["b"], nit=nit, sec=round(time.time() - t, 1), msg=msg[:60])
                with out.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
