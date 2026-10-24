"""calibration_table.txt from fits.jsonl and the shipped truth: errors of every fit on the six hidden datasets and
the tolerance rule (smallest multiple of 0.01 >= 1.2 x the largest |error| of the two correct methods)."""
import json
import math
import os
HERE = os.path.dirname(os.path.abspath(__file__))
truth = json.load(open(os.path.join(HERE, "..", "..", "tests", "data", "ground_truth.json")))
rows = [json.loads(l) for l in open(os.path.join(HERE, "fits.jsonl"))]
rows = [r for r in rows if r["dataset"].startswith("hidden_")]
keys = ("change_1", "change_2")
out = ["errors (estimate - truth) on the hidden datasets; seconds = wall time of the fit on the author's laptop", ""]
labels = sorted({r["label"] for r in rows}, key=lambda m: (m not in ("ref", "comparator"), m))
worst = {}
for m in labels:
    out.append(m)
    for r in sorted((r for r in rows if r["label"] == m), key=lambda r: r["dataset"]):
        t = truth[r["dataset"]]
        e = [r["estimate"][k] - t[k] for k in keys]
        out.append(f"  {r['dataset']}: change_1 {r['estimate']['change_1']:+.5f} (truth {t['change_1']:+.5f}, error {e[0]:+.5f}); "
                   f"change_2 {r['estimate']['change_2']:+.5f} (truth {t['change_2']:+.5f}, error {e[1]:+.5f}); {r['secs']:.0f} s")
        if m in ("ref", "comparator"):
            for k, v in zip(keys, e):
                if abs(v) > worst.get(k, (0, ""))[0]:
                    worst[k] = (abs(v), f"{m}, {r['dataset']}")
out.append("")
out.append("tolerance rule: smallest multiple of 0.01 that is >= 1.2 x the largest |error| of the reference (ref) and the")
out.append("structurally independent comparator over the six hidden datasets")
for k in keys:
    w, where = worst[k]
    tol = math.ceil(round(1.2 * w / 0.01, 9)) * 0.01
    out.append(f"  {k}: 1.2 x {w:.5f} ({where}) = {1.2 * w:.5f} -> {tol:.3f}")
open(os.path.join(HERE, "calibration_table.txt"), "w", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out[-3:]))
