"""calibration_table.txt from fits.jsonl and the shipped truth: errors of every fit on the six hidden datasets and the
tolerance rule (smallest multiple of 0.01 >= 1.2 x the largest |error| of the two correct methods, the reference and the
structurally independent comparator)."""
import json
import math
import os
HERE = os.path.dirname(os.path.abspath(__file__))
truth = json.load(open(os.path.join(HERE, "..", "..", "tests", "data", "ground_truth.json")))
rows = [json.loads(l) for l in open(os.path.join(HERE, "fits.jsonl"))]
rows = [r for r in rows if r["dataset"].startswith("hidden_")]
keys = ("log10_mfpt_1", "log10_mfpt_2")
out = ["errors (estimate - truth, log10 units) on the six hidden datasets; seconds = wall time of the fit on the author's",
       "laptop (several fits sharing four cores); every record is in fits.jsonl with the SHA-256 of the frames file", ""]
methods = sorted({r["method"] for r in rows}, key=lambda m: (m not in ("reference", "comparator"), m))
worst = {}
for m in methods:
    out.append(m)
    nfail = 0
    for r in sorted((r for r in rows if r["method"] == m), key=lambda r: r["dataset"]):
        t = truth[r["dataset"]]
        e = [r["answer"][k] - t[k] for k in keys]
        out.append(f"  {r['dataset']}: log10_mfpt_1 {r['answer'][keys[0]]:.4f} (truth {t[keys[0]]:.4f}, error {e[0]:+.4f}); "
                   f"log10_mfpt_2 {r['answer'][keys[1]]:.4f} (truth {t[keys[1]]:.4f}, error {e[1]:+.4f}); {r['seconds']:.0f} s")
        if m in ("reference", "comparator"):
            for k, v in zip(keys, e):
                if abs(v) > worst.get(k, (0, ""))[0]:
                    worst[k] = (abs(v), f"{m}, {r['dataset']}")
    out.append("")
out.append("tolerance rule: smallest multiple of 0.01 that is >= 1.2 x the largest |error| of the reference and the")
out.append("structurally independent comparator over the six hidden datasets")
for k in keys:
    w, where = worst[k]
    tol = math.ceil(round(1.2 * w / 0.01, 9)) * 0.01
    out.append(f"  {k}: 1.2 x {w:.5f} ({where}) = {1.2 * w:.5f} -> {tol:.3f}")
open(os.path.join(HERE, "calibration_table.txt"), "w", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out[-3:]))
