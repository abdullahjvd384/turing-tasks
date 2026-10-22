import sys, time, json, math
sys.path.insert(0, "../../../tasks/task-393545/solution")
import numpy as np
import estimate as E
ds = sys.argv[1]
root = "../../../tasks/task-393545/" + ("environment/data/" if ds.startswith("dataset") else "tests/data/")
import shutil, os, tempfile
d = root + ds
if not ds.startswith("dataset"):
    tmp = tempfile.mkdtemp(); shutil.copy(d + "/hidden_records.csv", tmp + "/records.csv"); d = tmp
kw = dict(arg.split("=") for arg in sys.argv[2:])
kw = {k: int(v) for k, v in kw.items()}
t0 = time.time()
Z, AB, MS, off = E.load(d)
p, em, ll = E.fit(Z, AB, MS, off, verbose=True, **kw)
res = E.summarise(p, em)
truth = json.load(open("dev_truth.json"))[ds] if ds.startswith("dataset") else json.load(open("../../../tasks/task-393545/tests/data/ground_truth.json"))[ds]
print(ds, kw, "ll", round(ll, 2), "sec", round(time.time() - t0, 1))
for k in sorted(res):
    print(f"  {k:22s} est {res[k]:8.3f} true {truth[k]:8.3f} rel {res[k]/truth[k]-1:+.4f}")
print("  miss", em.m, "delta sd", em.delta.std())
