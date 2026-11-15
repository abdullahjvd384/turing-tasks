"""Run one method on one dataset folder (laptop calibration and science controls for #392762).

usage: python runfit.py METHOD DATA_DIR OUT_STEM
  writes OUT_STEM.json (answer in the output contract) and OUT_STEM.diag.json; method `ref` also writes the
  reporting variant noinherit (legs of evoked decisions scored exogenous) as OUT_STEM.noinherit.json.
methods: ref alt_ar alt_mmpp none bursts exo nocomp nolevel indep common v393492 smoother_s3 smoother_s15
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOL = ROOT / "tasks" / "task-392762" / "solution"
sys.path.insert(0, str(SOL)); sys.path.insert(0, str(SOL / "evidence"))
import numpy as np  # noqa: E402
import estimate as ref  # noqa: E402

sys.modules["ref_core"] = ref
import alternatives as alt  # noqa: E402


def zero_antic(path_in, path_out):
    r = json.loads(Path(path_in).read_text())
    A = np.maximum(np.asarray(r["branching_matrix"], float), 0.0)
    ans = {"branching_matrix": A.round(6).tolist(),
           "endogenous_fraction": np.clip(r["endogenous_fraction"], 0, 1).round(6).tolist(),
           "anticipatory_fraction": [0.0, 0.0, 0.0]}
    Path(path_out).write_text(json.dumps(ans, indent=1))


def main(method, data, stem):
    t0 = time.time()
    diag = {}
    if method in ("v393492", "smoother_s3", "smoother_s15"):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "o.json"
            if method == "v393492":
                cmd = [sys.executable, str(ROOT / "tasks/task-393492/solution/estimate.py")]
            else:
                cmd = [sys.executable, str(SOL / "evidence" / "smoother_gpt.py"), "--smooth", method.split("_s")[1]]
            subprocess.run(cmd + ["--data-dir", data, "--output", str(out)], check=True)
            zero_antic(out, stem + ".json")
    else:
        kw = {"ref": {}, "none": dict(mode=0), "bursts": dict(mode=2), "exo": dict(mode=3),
              "nocomp": dict(comp=False), "nolevel": dict(level_model=ref.FlatLevel),
              "indep": dict(level_model=ref.IndependentLevel), "common": dict(level_model=ref.CommonLevel)}
        if method in kw:
            est, diag = ref.fit(data, **kw[method])
        else:
            est, diag = alt.fit(data, method.split("_")[1])
        Path(stem + ".json").write_text(json.dumps(ref.answer(est), indent=1))
        if method == "ref":
            ni = dict(est); ni["A"] = est["A_noinherit"]; ni["f"] = est["f_noinherit"]
            Path(stem + ".noinherit.json").write_text(json.dumps(ref.answer(ni), indent=1))
    diag["seconds"] = round(time.time() - t0, 1)
    Path(stem + ".diag.json").write_text(json.dumps(diag, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
