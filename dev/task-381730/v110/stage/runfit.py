"""Run one fit inside the agent image: python3 runfit.py METHOD DATASET OUTFILE (2 numba threads, BLAS 1 thread)."""
import json, os, subprocess, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
m, ds, out = sys.argv[1:4]
d = f"/work/data/{ds}"
t0 = time.time()
if m == "ref":
    subprocess.run(["python3", "/work/estimate.py", "--data-dir", d, "--output", out], check=True)
elif m.startswith("smoother_s"):
    subprocess.run(["python3", "/work/smoother_gpt.py", "--data-dir", d, "--output", out, "--smooth", m[len("smoother_s"):]],
                   check=True, stdout=subprocess.DEVNULL)
else:
    subprocess.run(["python3", "-c", f"import sys; sys.argv=['x','--data-dir','{d}','--output','{out}']; "
                    f"sys.path.insert(0,'/work'); import old_controls; old_controls.main('{m}')"], check=True)
r = json.load(open(out)); r["secs"] = round(time.time() - t0, 1)
json.dump(r, open(out, "w"))
print(m, ds, r["secs"], "s", flush=True)
