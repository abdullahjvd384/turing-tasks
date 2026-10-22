"""Table of the profile-likelihood drops (profile_final.jsonl, task 393545): for every hidden file, state and
scored quantity, ll_free - ll_constrained at truth x (1 - tol) and truth x (1 + tol). Rule: both >= 3.0."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
recs = [json.loads(l) for l in (HERE / "profile_final.jsonl").read_text().splitlines()]
free = {r["file"]: r for r in recs if r["which"] == "free"}
con = {}
for r in recs:
    if r["which"] != "free":
        con[(r["file"], r["which"], r["side"])] = r      # later records override earlier ones
print("Profile likelihood of each scored quantity on the shipped hidden files (task 393545).")
print("Free fit: reference EM continued until the log-likelihood gain per iteration is below 1e-3. Constrained fit:")
print("the quantity pinned at truth x (1 -/+ tol) (exact constrained bout-length M-step), warm-started from the free")
print("fit, same stopping rule. drop = ll_free - ll_constrained; the rule asks for >= 3.0 at both boundaries.\n")
print(f"{'file':9s} {'quantity':18s} {'tol':>5s} {'drop at -tol':>12s} {'drop at +tol':>12s}  free-fit estimate")
worst, n = 1e9, 0
for f in sorted(free):
    for st in ("encamped", "travelling"):
        for k in ("mean", "tw"):
            lo, hi = con.get((f, f"{st}:{k}", -1)), con.get((f, f"{st}:{k}", 1))
            key = f"{'mean' if k == 'mean' else 'tw_mean'}_{st}"
            dl = f"{lo['drop']:12.2f}" if lo else f"{'missing':>12s}"
            dh = f"{hi['drop']:12.2f}" if hi else f"{'missing':>12s}"
            tol = (lo or hi or {}).get("tol", float("nan"))
            print(f"{f:9s} {st + ' ' + k:18s} {tol:5.2f} {dl} {dh}  {free[f]['est'][key]:.3f}")
            for r in (lo, hi):
                if r:
                    worst = min(worst, r["drop"]); n += 1
print(f"\n{n} boundaries; smallest drop {worst:.2f} ({'all >= 3.0' if worst >= 3.0 else 'SOME BELOW 3.0'})")
