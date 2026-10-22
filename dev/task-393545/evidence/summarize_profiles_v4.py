"""Table of the v4 profile-likelihood drops (profile_v4.jsonl, task 393545): for every hidden file and scored quantity,
ll_free - ll_constrained at truth x (1 - tol) and truth x (1 + tol). Rule: both >= 3.0 and the pinned value attained.
For each boundary the latest attained record is used (records of failed attempts are listed separately)."""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
recs = [json.loads(l) for l in (HERE / "profile_v4.jsonl").read_text().splitlines()]
free = {r["file"]: r for r in recs if r["which"] == "free"}
best, failed = {}, []
for r in recs:
    if r["which"] == "free":
        continue
    key = (r["file"], r["which"], r["side"])
    if r.get("attained"):
        best[key] = r
    else:
        failed.append(key)
print("Profile likelihood of each scored quantity on the shipped hidden files (task 393545, v4).")
print("Free fit: the reference EM continued until the log-likelihood gains less than 0.01 per iteration. Constrained")
print("fit: the scored quantity pinned at truth x (1 -/+ tol) (exact constrained M-steps for the means; for the SD the")
print("quadratic constraint linearised per step with the multiplier root-found on the exact SD, the target ramped over")
print("20 iterations), warm-started from the free fit, same stopping rule; the pinned value is checked at the end.")
print("drop = ll_free - ll_constrained; the rule asks for >= 3.0 at both boundaries.\n")
print(f"{'file':9s} {'quantity':16s} {'tol':>5s} {'drop at -tol':>12s} {'drop at +tol':>12s}  free-fit estimate")
drops = []
for f in sorted(free):
    for k in ("mean_encamped", "mean_travelling", "sd_encamped"):
        lo, hi = best.get((f, k, -1)), best.get((f, k, 1))
        tol = (lo or hi or {}).get("tol", float("nan"))
        cell = lambda r: f"{r['drop']:12.2f}" if r else f"{'missing':>12s}"
        print(f"{f:9s} {k:16s} {tol:5.2f} {cell(lo)} {cell(hi)}  {free[f]['est'][k]:.3f}")
        drops += [r["drop"] for r in (lo, hi) if r]
missing = 36 - len(drops)
print(f"\n{len(drops)} boundaries attained ({missing} missing); smallest drop {min(drops):.2f}, median "
      f"{statistics.median(drops):.2f} ({'all >= 3.0' if drops and min(drops) >= 3.0 and not missing else 'CHECK'})")
unresolved = sorted(set(failed) - set(best))
if unresolved:
    print("not attained:", unresolved)
