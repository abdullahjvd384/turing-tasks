"""One fit: python runfit.py data_dir out_json method [option]. Writes the answer (three keys) plus secs."""
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "tasks", "task-404488"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


data, out, method = sys.argv[1:4]
opt = sys.argv[4] if len(sys.argv) > 4 else "full"
t0 = time.time()
if method == "ref":
    E = load(os.path.join(TASK, "solution", "estimate.py"), "est")
    if opt in ("full", "lastprint", "linear", "merge2"):
        ans = E.answer(E.fit(data, mode=opt))
    elif opt == "merge2_nolevel":
        ans = E.answer(E.fit(data, mode="merge2", level="none"))
    elif opt == "nolevel":
        ans = E.answer(E.fit(data, level="none"))
    elif opt == "perfect":                       # exact recognition (eps = delta = 0): the crux-free control
        ans = E.answer(E.fit(data, mode="perfect"))
    elif opt == "indep":                         # three independent levels, no common factor
        ans = E.answer(E.fit(data, level="indep"))
    elif opt.startswith("smooth:"):
        ans = E.answer(E.fit(data, level=opt))
    elif opt.startswith("seed:"):
        ans = E.answer(E.fit(data, seed=int(opt.split(":")[1])))
    else:
        raise SystemExit("unknown option " + opt)
elif method == "v393492":
    V = load(os.path.join(HERE, "proto", "v393492.py"), "v393492")
    r = V.estimate(data)
    ans = dict(r, abandoned_share=[0.0, 0.0, 0.0])       # its model abandons nothing
elif method.startswith("smoother_s"):
    import subprocess
    sm = os.path.join(TASK, "solution", "evidence", "smoother_gpt.py")
    subprocess.run([sys.executable, sm, "--data-dir", data, "--output", out + ".tmp", "--smooth",
                    method[len("smoother_s"):]], check=True)
    ans = json.load(open(out + ".tmp")); os.remove(out + ".tmp")
    ans["abandoned_share"] = [0.0, 0.0, 0.0]          # its model (plain Hawkes sum) abandons nothing
elif method == "approx_em":                       # external solver artifact run on v1.0.0 (dev/task-404488/claude_sol)
    import subprocess
    subprocess.run([sys.executable, os.path.join(HERE, "claude_sol", "estimate.py"), "--data-dir", data,
                    "--output", out + ".tmp"], check=True)
    ans = json.load(open(out + ".tmp")); os.remove(out + ".tmp")
elif method in ("alt_a", "alt_b"):
    A = load(os.path.join(TASK, "solution", "evidence", "alternatives.py"), "alts")
    ans = A.estimate(data, method)
else:
    raise SystemExit("unknown method " + method)
ans["secs"] = round(time.time() - t0, 1)
with open(out, "w") as fh:
    json.dump(ans, fh, indent=1)
print(json.dumps(ans))
