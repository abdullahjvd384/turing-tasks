"""dev/task-393545/evidence/fits/*.json -> tasks/task-393545/solution/evidence/fits.jsonl (sorted, no stderr)"""
import glob, json
recs = []
for f in sorted(glob.glob("dev/task-393545/evidence/fits/*.json")):
    r = json.load(open(f))
    assert r["returncode"] == 0 and r["estimate"] is not None, f
    recs.append({k: r[k] for k in ("label", "dataset", "sha256", "secs", "estimate")})
recs.sort(key=lambda r: (r["label"], r["dataset"]))
with open("tasks/task-393545/solution/evidence/fits.jsonl", "w", newline="\n") as fh:
    for r in recs:
        fh.write(json.dumps(r, sort_keys=True) + "\n")
print(len(recs), "records")
