import sys, time, json
sys.path.insert(0, "../../../tasks/task-393545/solution")
import estimate as E
ds = sys.argv[1]
root = "../../../tasks/task-393545/"
import shutil, tempfile
if ds.startswith("dataset"):
    d = root + "environment/data/" + ds; tr = json.load(open("dev_truth.json"))[ds]
else:
    d = tempfile.mkdtemp(); shutil.copy(root + f"tests/data/{ds}/hidden_records.csv", d + "/records.csv")
    tr = json.load(open(root + "tests/data/ground_truth.json"))[ds]
t0 = time.time()
Z, AB, MS, off = E.load(d)
h, w, em, ll = E.fit(Z, AB, MS, off, verbose=True)
r = E.summarise(h, w, em)
print(ds, "sec", round(time.time() - t0, 1), {k: (round(r[k], 3), round(r[k] / tr[k] - 1, 4)) for k in r})
print("w", w.round(3))
