"""Run the Claude trial artifact (claude_sol/estimate.py) on data dirs; writes fits/<tag>/<name>.json."""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
def job(args):
    sol, tag, name, d = args
    out = os.path.join(HERE, "fits", tag, name + ".json")
    if os.path.exists(out): return name, "cached"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(sol, "estimate.py"), "--data-dir", d, "--output", out + ".tmp"], env=env, capture_output=True, text=True)
    if r.returncode or not os.path.exists(out + ".tmp"): return name, "FAIL " + r.stderr[-300:]
    a = json.load(open(out + ".tmp")); a["secs"] = time.time() - t
    json.dump(a, open(out, "w")); os.remove(out + ".tmp")
    return name, "%.0fs" % a["secs"]
if __name__ == "__main__":
    sol, tag, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    dirs = [l.split() for l in open(sys.argv[4]) if l.strip()]
    os.makedirs(os.path.join(HERE, "fits", tag), exist_ok=True)
    with ThreadPoolExecutor(nw) as ex:
        for n, s in ex.map(job, [(sol, tag, n, d) for n, d in dirs]): print(n, s, flush=True)
