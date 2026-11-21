"""Run one method on one dataset folder (calibration, class edges and science controls of #381775 v2).

usage: python runfit.py METHOD DATA_DIR OUT_STEM
  writes OUT_STEM.json (answer in the output contract) and OUT_STEM.diag.json (the fit summary, seconds).
methods: ref fine grid ou (correct methods); indep nolevel naive iid busystart smooth5 smooth15 smooth45 (controls)
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOL = ROOT / "tasks" / "task-381775" / "solution"
sys.path.insert(0, str(SOL)); sys.path.insert(0, str(SOL / "evidence"))
import numpy as np  # noqa: E402

KW = {"ref": {}, "indep": dict(level="indep"), "nolevel": dict(level="none"), "naive": dict(mode="naive"),
      "iid": dict(mode="iid"), "busystart": dict(mode="busystart"), "smooth5": dict(smooth=5.0),
      "smooth15": dict(smooth=15.0), "smooth45": dict(smooth=45.0), "ref2000": dict(sweeps=2000)}


def answer(est):
    A = np.asarray(est["A"]); A = np.where(A < 1e-4, 0.0, A)
    f = np.clip(np.asarray(est["f"]), 0.0, 1.0)
    return {"cascade_matrix": [[float(x) for x in row] for row in A.round(6)],
            "caused_fraction": [float(x) for x in f.round(6)]}


def main(method, data, stem):
    t0 = time.time()
    if method == "fine":
        import fine_variant as mod
        est = mod.fit(data)
    elif method == "ou":
        import ou_level as mod
        est = mod.fit(data)
    elif method == "grid":
        import grid_comparator as mod
        est = mod.fit(data)
    else:
        import estimate as mod
        est = mod.fit(data, **KW[method])
    Path(stem + ".json").write_text(json.dumps(answer(est), indent=1))
    est["seconds"] = round(time.time() - t0, 1)
    est["method"] = method
    Path(stem + ".diag.json").write_text(json.dumps(est, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
