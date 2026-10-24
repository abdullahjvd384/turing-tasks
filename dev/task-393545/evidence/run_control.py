"""compute one science control on one prepared dataset; record estimate, time, input fingerprint"""
import hashlib, json, os, sys, time
sys.path.insert(0, "tasks/task-393545/solution/evidence")
import science_controls as controls
control, ds = sys.argv[1:3]
W = "dev/task-393545/work"; out_dir = "dev/task-393545/evidence/fits"; os.makedirs(out_dir, exist_ok=True)
fp = hashlib.sha256(open(f"{W}/{ds}/log.csv", "rb").read()).hexdigest()
t0 = time.time(); est = controls.run(control, f"{W}/{ds}"); secs = time.time() - t0
assert hashlib.sha256(open(f"{W}/{ds}/log.csv", "rb").read()).hexdigest() == fp
rec = dict(label=control, dataset=ds, sha256=fp, secs=round(secs, 1), returncode=0, estimate=est)
json.dump(rec, open(f"{out_dir}/{control}_{ds}.json", "w"), indent=1)
print(json.dumps(rec), flush=True)
