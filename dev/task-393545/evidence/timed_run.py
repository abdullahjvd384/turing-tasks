"""run an estimator script on one prepared dataset; record estimates, wall time and the input fingerprint
usage: timed_run.py <script.py> <label> <dataset>"""
import hashlib, json, os, subprocess, sys, time
script, label, ds = sys.argv[1:4]
W = "dev/task-393545/work"
out_dir = "dev/task-393545/evidence/fits"
os.makedirs(out_dir, exist_ok=True)
fp = hashlib.sha256(open(f"{W}/{ds}/log.csv", "rb").read()).hexdigest()       # hash BEFORE the fit
tmp = f"{out_dir}/{label}_{ds}.out.json"
t0 = time.time()
r = subprocess.run([sys.executable, script, "--data-dir", f"{W}/{ds}", "--output", tmp], capture_output=True, text=True)
secs = time.time() - t0
assert hashlib.sha256(open(f"{W}/{ds}/log.csv", "rb").read()).hexdigest() == fp, "input changed during the fit"
rec = dict(label=label, dataset=ds, sha256=fp, secs=round(secs, 1), returncode=r.returncode,
           estimate=json.load(open(tmp)) if r.returncode == 0 else None, stderr=r.stderr[-2000:])
json.dump(rec, open(f"{out_dir}/{label}_{ds}.json", "w"), indent=1)
os.remove(tmp) if os.path.exists(tmp) else None
print(json.dumps({k: rec[k] for k in ("label", "dataset", "secs", "returncode", "estimate")}), flush=True)
