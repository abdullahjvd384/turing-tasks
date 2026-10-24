"""write a candidate dataset (spec = SPECS[base] updated with a JSON override) to dev/task-393545/work/<out>/ under
the documented names, with its exact truth in truth.json (development only; never shipped)"""
import json, os, sys
sys.path.insert(0, "tasks/task-393545/tests")
import generate_data as G
base, out, override = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
spec = dict(G.SPECS[base]); spec.update(override)
d = f"dev/task-393545/work/{out}"
tr, facts = G.write_dataset(out, spec, d, "")
json.dump({"spec": spec, "truth": tr, "facts": facts}, open(f"{d}/truth.json", "w"), indent=1)
print(json.dumps({"truth": tr, "facts": facts}))
