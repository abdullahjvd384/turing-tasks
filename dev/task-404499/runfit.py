"""One calibration / control fit: python runfit.py METHOD DATASET  ->  cal/out/METHOD_DATASET.json (+ .diag.json)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
method, ds = sys.argv[1], sys.argv[2]
data = os.path.join(HERE, "cal", "data", ds)
out = os.path.join(HERE, "cal", "out", f"{method}_{ds}.json")
tic = time.time()
if method in ("alt_a", "alt_b"):
    sys.path.insert(0, os.path.join(ROOT, "tasks", "task-404499", "solution", "evidence"))
    import alternatives as A
    ans, diag = A.run(method[-1], data)
elif method.startswith("smoother_s"):
    import subprocess
    sm = os.path.join(ROOT, "tasks", "task-404499", "solution", "evidence", "smoother_gpt.py")
    subprocess.run([sys.executable, sm, "--data-dir", data, "--output", out + ".tmp", "--smooth", method[len("smoother_s"):]], check=True)
    ans = json.load(open(out + ".tmp")); os.remove(out + ".tmp"); ans["released_fraction"] = [0.0, 0.0, 0.0]; diag = {}
elif method == "v393492":
    sys.path.insert(0, os.path.join(HERE, "proto"))
    import v393492 as V
    ans = V.estimate(data); ans["released_fraction"] = [0.0, 0.0, 0.0]; diag = {}
else:
    sys.path.insert(0, os.path.join(ROOT, "tasks", "task-404499", "solution"))
    import estimate as E
    mode = "full" if method in ("ref", "nolevel") else method
    est, diag = E.fit(data, mode=mode, nolevel=(method == "nolevel"))
    ans = E.answer(est)
    if method == "ref":
        json.dump(diag["noinherit"], open(out.replace(".json", ".noinherit.json"), "w"), indent=1)
diag["wall"] = round(time.time() - tic, 1)
json.dump(diag, open(out.replace(".json", ".diag.json"), "w"), indent=1)
json.dump(ans, open(out, "w"), indent=1)
