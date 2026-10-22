"""Screen methods on development datasets (direct calls, no verifier). usage: python screen.py out.jsonl ds... -- methods..."""
import json, sys, time
import controls as C
args = sys.argv[2:]
k = args.index("--")
dss, methods = args[:k], args[k + 1:]
truth = json.load(open("dev_truth.json"))
gt = json.load(open("../../../tasks/task-393545/tests/data/ground_truth.json"))
import shutil, tempfile
for ds in dss:
    if ds.startswith("dataset"):
        d = "../../../tasks/task-393545/environment/data/" + ds
        tr = truth[ds]
    else:
        d = tempfile.mkdtemp(); shutil.copy(f"../../../tasks/task-393545/tests/data/{ds}/hidden_records.csv", d + "/records.csv")
        tr = gt[ds]
    for m in methods:
        t0 = time.time()
        try:
            r = C.METHODS[m](d)
            err = {k2: round(r[k2] / tr[k2] - 1, 4) for k2 in C.KEYS}
        except Exception as exc:
            r, err = None, repr(exc)
        rec = {"ds": ds, "method": m, "sec": round(time.time() - t0, 1), "err": err, "est": r}
        print(json.dumps(rec), flush=True)
        open(sys.argv[1], "a").write(json.dumps(rec) + "\n")
