"""Grade a concept-trial SPT estimator: |alpha_hat - alpha| <= TOL on every hidden set.

usage: python grade_trial.py <estimator_dir>   (estimator_dir/estimate.py --data-dir D --output F)
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
TOL = 0.07


def main(est_dir):
    truth = json.loads((HERE / "hidden" / "truth.json").read_text())
    res, ok = {}, True
    for name, t in truth.items():
        out = Path(tempfile.mkdtemp()) / "out.json"
        t0 = time.time()
        p = subprocess.run([sys.executable, str(Path(est_dir) / "estimate.py"), "--data-dir", str(HERE / "hidden" / name),
                            "--output", str(out)], capture_output=True, text=True, timeout=900)
        sec = round(time.time() - t0)
        try:
            a = json.loads(out.read_text())["alpha"]
            err = float(a) - t["alpha"]
        except Exception as exc:
            res[name] = {"error": repr(exc)[:200], "stderr": p.stderr[-300:]}
            ok = False
            print(name, res[name], flush=True)
            continue
        res[name] = {"artefact": t["artefact"], "alpha": t["alpha"], "est": round(float(a), 4), "err": round(err, 4),
                     "pass": abs(err) <= TOL, "sec": sec, "reference_err": t["reference_err"]}
        ok &= abs(err) <= TOL
        print(name, res[name], flush=True)
    print(json.dumps({"reward": int(ok)}))


if __name__ == "__main__":
    main(sys.argv[1])
