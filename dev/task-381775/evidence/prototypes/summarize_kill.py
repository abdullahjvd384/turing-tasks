"""Table and verdict of the kill test against the criteria of PROJECT_LOG.md §2.3-2.4.

Usage: python summarize_kill.py RUNS.jsonl [--tol X] [--ref METHOD] [--md OUT.md]
Without --tol the provisional tolerance is (worst |error| of the reference) / 0.8.
"""
import json
import sys
from collections import defaultdict

import numpy as np

GROUPS = {
    "i": ["re_dl", "pet_peese", "top10", "sel3", "sel4"],
    "ii": ["flexG_4", "flexG_8", "mixG_4"],
    "iv": ["sigpos_norm", "sig2_norm", "t4_norm", "sigpos_flex", "sig2_flex", "t4_flex"],
}
DOUBLY_MISSPECIFIED = (2, 4)


def group_of(m, ref):
    if m == ref:
        return "v"
    for g, ms in GROUPS.items():
        if m in ms:
            return g
    if m.startswith("sieve_") or m.startswith("mixcells_"):
        return "iii"
    return "other"


def load(path):
    err = defaultdict(dict)          # method -> (type, rep) -> err
    info = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["method"] == "__done__":
                info[(r["type"], r["rep"])] = r
            else:
                err[r["method"]][(r["type"], r["rep"])] = r["err"] if r["est"] == r["est"] else np.nan
    return err, info


def stats(e, types, reps, tol):
    out = {}
    passes = {}
    for t in types:
        v = np.array([e.get((t, r), np.nan) for r in reps], float)
        ok = np.isfinite(v)
        p = ok & (np.abs(np.where(ok, v, 0.0)) <= tol)
        passes[t] = p
        out[t] = dict(n=int(ok.sum()), bias=float(np.mean(v[ok])) if ok.any() else np.nan,
                      sd=float(np.std(v[ok], ddof=1)) if ok.sum() > 1 else np.nan,
                      worst=float(np.max(np.abs(v[ok]))) if ok.any() else np.nan,
                      rate=float(p.mean()), nan=int((~ok).sum()))
    J = int(np.all([passes[t] for t in types], axis=0).sum())
    Pi = float(np.prod([out[t]["rate"] for t in types]))
    worst = float(np.nanmax([out[t]["worst"] for t in types]))
    return out, J, Pi, worst


def main():
    args = sys.argv[1:]
    path = args[0]
    tol = float(args[args.index("--tol") + 1]) if "--tol" in args else None
    ref = args[args.index("--ref") + 1] if "--ref" in args else "ref"
    md = args[args.index("--md") + 1] if "--md" in args else None
    err, info = load(path)
    types = sorted({k[0] for k in info})
    reps = sorted({k[1] for k in info})
    complete = [r for r in reps if all((t, r) in info for t in types)]
    L = []
    L.append("Runs: `%s`; types %s; replicates complete for every type: %d (of %d seen)."
             % (path.replace("\\", "/").split("/")[-1], types, len(complete), len(reps)))
    reps = complete
    ref_worst = stats(err[ref], types, reps, 1.0)[3]
    if tol is None:
        tol = ref_worst / 0.8
        L.append("Reference worst |error| over %d fits: **%.4f** -> provisional tolerance "
                 "%.4f / 0.8 = **%.4f**." % (len(types) * len(reps), ref_worst, ref_worst, tol))
    else:
        L.append("Reference worst |error| %.4f; tolerance fixed at **%.4f**." % (ref_worst, tol))
    L.append("")
    L.append("Cells: bias / SD / worst |error| / pass rate at the tolerance. J = replicates (of %d) "
             "with all types within tolerance; Pi = product of the per-type pass rates."
             % len(reps))
    L.append("")
    L.append("| Group | Method | " + " | ".join("T%d" % t for t in types) + " | worst | J | Pi |")
    L.append("|---|---|" + "---|" * (len(types) + 3))
    order = {"i": 0, "ii": 1, "iii": 2, "iv": 3, "v": 4, "other": 5}
    res = {}
    for m in sorted(err, key=lambda m: (order[group_of(m, ref)], m)):
        st, J, Pi, worst = stats(err[m], types, reps, tol)
        res[m] = (st, J, Pi, worst)
        cells = ["%+.3f / %.3f / %.3f / %.0f%%%s" % (st[t]["bias"], st[t]["sd"], st[t]["worst"],
                 100 * st[t]["rate"], " (%d failed fits)" % st[t]["nan"] if st[t]["nan"] else "")
                 for t in types]
        L.append("| %s | `%s` | %s | %.3f | %d | %.3f |" % (group_of(m, ref), m, " | ".join(cells),
                                                             worst, J, Pi))
    L.append("")
    # ---- criteria
    L.append("**C1** (any method of (i), (ii), (iv) with J >= 1 or Pi >= 0.05):")
    hit1 = [(m, res[m][1], res[m][2]) for m in res if group_of(m, ref) in ("i", "ii", "iv")
            and (res[m][1] >= 1 or res[m][2] >= 0.05)]
    L.append("- " + ("HIT: " + ", ".join("`%s` (J=%d, Pi=%.3f)" % h for h in hit1) if hit1
                     else "not hit."))
    sv = {m: res[m] for m in res if group_of(m, ref) == "iii"}
    if sv:
        best = min(sv, key=lambda m: sv[m][3])
        ratio = sv[best][3] / ref_worst
        L.append("**C2** (best sieve worst |error| <= 1.5 x reference worst): best configuration "
                 "`%s`, worst %.4f = %.2f x reference worst %.4f -> %s."
                 % (best, sv[best][3], ratio, ref_worst, "HIT" if ratio <= 1.5 else "not hit"))
        flag = [(m, sv[m][1], sv[m][2]) for m in sv if sv[m][1] >= 1 or sv[m][2] >= 0.05]
        L.append("- additional flag (any sieve with J >= 1 or Pi >= 0.05): "
                 + (", ".join("`%s` (J=%d, Pi=%.3f)" % h for h in flag) if flag else "none."))
    L.append("**C3** (reference biased: |mean error| > 2 SD/sqrt(n)):")
    st = res[ref][0]
    for t in types:
        se = st[t]["sd"] / np.sqrt(st[t]["n"])
        z = st[t]["bias"] / se
        L.append("- T%d: mean %+.4f, SE %.4f, %.2f SE -> %s" % (
            t, st[t]["bias"], se, z,
            "HIT (above 3 SE)" if abs(z) > 3 else "confirmation run needed" if abs(z) > 2 else "ok"))
    L.append("**C4** (standard model within tolerance on a doubly misspecified type, any replicate):")
    for m in ("sel4", "sel3"):
        if m in res:
            L.append("- `%s`: " % m + "; ".join(
                "T%d %d of %d%s" % (t, round(res[m][0][t]["rate"] * len(reps)), len(reps),
                                    " (doubly misspecified -> HIT)" if t in DOUBLY_MISSPECIFIED
                                    and res[m][0][t]["rate"] > 0 else "") for t in types))
    # ---- reference structure and runtime
    secs = [info[(t, r)]["info"]["ref"]["secs"] for t in types for r in reps
            if "ref" in info[(t, r)].get("info", {})]
    if secs:
        L.append("")
        L.append("Reference runtime per dataset (3 processes on a 4-core laptop, 1 thread each): "
                 "median %.0f s, max %.0f s." % (np.median(secs), np.max(secs)))
        L.append("")
        L.append("| Type | structures chosen (C components, R ramps): count | forced by the fit check |")
        L.append("|---|---|---|")
        for t in types:
            cnt = defaultdict(int); forced = 0
            for r in reps:
                i = info[(t, r)]["info"].get("ref")
                if i:
                    cnt[(i["C"], i["R"])] += 1; forced += i["forced"] > 0
            L.append("| T%d | %s | %d |" % (t, ", ".join("(%d,%d): %d" % (k[0], k[1], v)
                                            for k, v in sorted(cnt.items())), forced))
    text = "\n".join(L)
    print(text)
    if md:
        with open(md, "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
