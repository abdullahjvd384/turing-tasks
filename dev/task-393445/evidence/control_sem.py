"""Science controls of task 393445, computed once outside the verifier and graded there by replay
(controls.py, replay_answers.json). Each control is the reference (solution/estimate.py) with ONE part of the
model removed; it must score 0.
  beta0    crux omitted: reply delays independent of salience (beta held at 0); the #393474-type model
  nocm     no co-evoked term: every fast call must be a reply or spontaneous
  smoother_w2 / smoother_w8: GPT-6's pooled smoother (dev/shared lineage, #393474 port) at two widths, which has no
           salience-latency coupling (latency_exponent reported as 0)
Module globals are patched before the first numba compilation, so every control runs in its own process.

usage: python control_sem.py CONTROL DATA_DIR OUT_JSONL [TAG]
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tasks" / "task-393445" / "solution"))


def make(name):
    """ref / beta0 / nocm / smoother_w<width>, and the two correct alternatives (calibration fits only; in the
    verifier they run live from their original files, run_controls.py)."""
    if name == "independent":
        sys.path.insert(0, str(ROOT / "dev" / "task-393445" / "alt"))
        import numpy as np
        import comparator

        def est(d):
            fit = comparator.run(d)
            A = np.where(fit["A"] < 1e-4, 0.0, fit["A"])
            return {"response_matrix": [[round(float(v), 6) for v in row] for row in A],
                    "salience_variance": round(max(fit["V"], 0.0), 6),
                    "latency_exponent": round(min(max(fit["beta"], 0.0), 1.0), 6)}
        return est
    if name == "exact_variant":
        sys.path.insert(0, str(ROOT / "dev" / "task-393445" / "alt"))
        import exact_variant
        return lambda d: exact_variant.e.estimate(d, seed=7)
    if name.startswith("smoother_w"):
        import smoother_gpt
        width = float(name[len("smoother_w"):])
        return lambda d: smoother_gpt.estimate(d, width)
    import estimate as e
    if name == "beta0":
        e.B_BOUNDS = (0.0, 0.0)
    elif name == "nocm":
        e.BURST_W = 0.0
    elif name != "ref":
        raise ValueError(name)
    return e.estimate


if __name__ == "__main__":
    name, ddir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    tag = sys.argv[4] if len(sys.argv) > 4 else name
    t0 = time.time()
    est = make(name)(ddir)
    import hashlib
    import numpy as np
    rec = {"tag": tag, "data": ddir.replace("\\", "/"), "secs": round(time.time() - t0, 1),
           "sha": hashlib.sha256(open(os.path.join(ddir, "calls.csv"), "rb").read()).hexdigest(), "est": est}
    tr_path = os.path.join(ddir, "truth.json")
    if os.path.exists(tr_path):
        tr = json.load(open(tr_path))
        A = np.asarray(est["response_matrix"]); At = np.asarray(tr["response_matrix"])
        rec.update(maxA=round(float(np.abs(A - At).max()), 4),
                   drho=round(float(max(abs(np.linalg.eigvals(A)))) - tr["spectral_radius"], 4),
                   relV=round((est["salience_variance"] - tr["salience_variance"]) / tr["salience_variance"], 4),
                   dbeta=round(est["latency_exponent"] - tr["latency_exponent"], 4))
    for attempt in range(30):
        try:
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            break
        except OSError:
            time.sleep(2)
    print(json.dumps({k: v for k, v in rec.items() if k != "est"}), flush=True)
