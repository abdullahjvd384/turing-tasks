"""Grade a blind-trial estimator directory on the hidden sites (local, outside Docker).

Each hidden site is copied to a fresh temporary directory as samples.csv / roads.csv, the program runs
with a 600 s limit in a fresh working directory, and |site_mean - truth| is reported against TOL from
tests/test_state.py. The real-verifier grading of the same programs is in control_results.json.

usage: python grade_trial.py ESTIMATOR_DIR [PYTHON]
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-381775"
import os
DATA = Path(os.environ.get("PS_DATA", TASK / "tests" / "data"))       # PS_DATA: an archived hidden set
TRUTH = json.loads((DATA / "ground_truth.json").read_text())
TOL = eval(re.search(r"^TOL = (\{[^}]*\})", (TASK / "tests" / "test_state.py").read_text(), re.M).group(1))


def main(est_dir, py):
    est = (Path(est_dir) / "estimate.py").resolve()
    worst, ok = 0.0, True
    for ds in sorted(TRUTH):
        work = Path(tempfile.mkdtemp(prefix="pstrial_"))
        (work / "data").mkdir()
        for name in ("samples.csv", "roads.csv", "site.json"):
            src = DATA / ds / f"hidden_{name}"
            if src.exists():
                shutil.copyfile(src, work / "data" / name)
        t0 = time.time()
        try:
            p = subprocess.run([py, str(est), "--data-dir", str(work / "data"), "--output", str(work / "out.json")],
                               cwd=work, capture_output=True, text=True, timeout=600)
            out = json.loads((work / "out.json").read_text())
            parts = []
            for key in TRUTH[ds]:
                if key not in out:
                    parts.append(f"{key}=MISSING")
                    ok = False
                    continue
                v = out[key]
                assert isinstance(v, (int, float)) and not isinstance(v, bool)
                err = float(v) - TRUTH[ds][key]
                passed = abs(err) <= TOL[key]
                ok &= passed
                worst = max(worst, abs(err) / TOL[key])
                parts.append(f"{key}={v:.4f} (true {TRUTH[ds][key]:.4f}, err {err:+.4f} = {abs(err) / TOL[key]:.2f} x TOL)"
                             f" {'PASS' if passed else 'FAIL'}")
            print(f"{ds}: " + "; ".join(parts) + f"  {time.time() - t0:.0f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"{ds}: ERROR {exc!r}", flush=True)
            ok = False
        finally:
            shutil.rmtree(work, ignore_errors=True)
    print(f"TOL={TOL}  worst |err|/TOL={worst:.2f}  reward={int(ok)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.executable)
