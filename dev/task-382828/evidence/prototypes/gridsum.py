import json, sys
from collections import defaultdict
tz, ts, tq = (float(x) for x in sys.argv[2:5])
by = defaultdict(dict)
for l in open(sys.argv[1]):
    d = json.loads(l)
    by[(d["variant"], d["rep"])][d["spec"]] = d
print(f"tolerances {tz} {ts} {tq}")
for (v, rep), ds in sorted(by.items(), key=lambda kv: (str(kv[0][1]), kv[0][0])):
    if len(sys.argv) > 5 and sys.argv[5] not in v:
        continue
    okab = [abs(d["err_zp"]) <= tz and abs(d["err_slope"]) <= ts for d in ds.values()]
    okq = [d["max_err_q"] <= tq for d in ds.values()]
    ok = [a and b for a, b in zip(okab, okq)]
    print(f"{v:36s} rep {rep!s:5s} n={len(ds)} pass all {sum(ok)} | zp+slope {sum(okab)} | q {sum(okq)} | min max_q {min(d['max_err_q'] for d in ds.values()):.3f} | worst zp {max(abs(d['err_zp']) for d in ds.values()):.3f} slope {max(abs(d['err_slope']) for d in ds.values()):.3f}")
