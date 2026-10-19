"""Summary of the profile-likelihood scans of the day effects (profile_day_effects.py) on the hidden files.
For each file: the best pair, every pair within 3.0 (95% region for two parameters) and 4.6 (99%) of the
minimum with its quantile errors, the truth's and the reviewer's pair (0.10, 0.80) distance from the minimum.
usage: python profile_summary.py   (reads logs/profile_hidden_*.jsonl and logs/profile_ridge_hidden_6.jsonl;
       writes logs/profile_summary.log)"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs" if (HERE / "logs").exists() else HERE      # the uploaded solution/evidence/ is flat
TRUE_FACTORS = {"hidden_1": (1.0, 7.0), "hidden_2": (0.45, 5.5), "hidden_3": (4.0, 2.0),
                "hidden_4": (7.0, 1.0), "hidden_5": (5.0, 0.5), "hidden_6": (1.0, 1.0)}
out = []
worst = [0.0, 0.0]
for k in range(1, 7):
    name = f"hidden_{k}"
    f = LOGS / f"profile_{name}.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    ridge = LOGS / f"profile_ridge_{name}.jsonl"           # profile_ridge_h6.py: pairs between grid points
    if ridge.exists():
        rows += [json.loads(l) for l in ridge.read_text().splitlines() if l.strip() and '"c_in"' in l]
    rows = list({(round(r["c_in"], 6), round(r["c_out"], 6)): r for r in rows}.values())   # truth may be a grid pair
    if not rows:
        out.append(f"{name}: no scan"); continue
    m = min(r["pen_obj"] for r in rows)
    out.append(f"{name}: {len(rows)} pairs; minimum objective {m:.2f}")
    for r in sorted(rows, key=lambda r: r["pen_obj"]):
        d = r["pen_obj"] - m
        tag = []
        if (r["c_in"], r["c_out"]) == TRUE_FACTORS[name]:
            tag.append("truth")
        if (r["c_in"], r["c_out"]) == (0.10, 0.80):
            tag.append("reviewer pair")
        if r.get("mle"):
            tag.append(f"free maximum-likelihood pair (reference with free factors: median "
                       f"{r['free_fit_err_median']:+.3f}, q95 {r['free_fit_err_q95']:+.3f})")
        if d <= 4.6 or tag:
            out.append(f"   ({r['c_in']:6.4g}, {r['c_out']:6.4g})  +{d:8.2f}  median {r['err_median']:+.3f}  "
                       f"q95 {r['err_q95']:+.3f}  {'95% region' if d <= 3.0 else ('99% region' if d <= 4.6 else '')}"
                       f"  {' '.join(tag)}")
            if d <= 4.6:
                worst = [max(worst[0], abs(r["err_median"])), max(worst[1], abs(r["err_q95"]))]
out.append(f"largest |error| over every pair in the 99% regions: median {worst[0]:.3f}, q95 {worst[1]:.3f}")
text = "\n".join(out)
print(text)
(LOGS / "profile_summary.log").write_text(text + "\n", encoding="utf-8")
