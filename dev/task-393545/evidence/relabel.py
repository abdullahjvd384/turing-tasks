"""cand5 is byte-identical to the regenerated hidden_5: carry its fit records over (non-grid methods, or 32-grid runs)"""
import json, os, glob, hashlib
h5 = hashlib.sha256(open("../work/hidden_5/log.csv", "rb").read()).hexdigest()
for f in glob.glob("fits/*_cand5.json"):
    r = json.load(open(f))
    assert r["sha256"] == h5
    if r["label"] in ("ref", "comparator", "one_cost", "reduced_form_6", "reduced_form_10") or r.get("grid32"):
        r["dataset"] = "hidden_5"
        out = f"fits/{r['label']}_hidden_5.json"
        if not os.path.exists(out):
            json.dump(r, open(out, "w"), indent=1)
            print("carried", r["label"])
