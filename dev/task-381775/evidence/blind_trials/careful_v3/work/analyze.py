import json, sys
import numpy as np
recs = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
ths = [6, 10, 15, 20, 25, 30, 40]
print("scenario".ljust(34), "true ", " ".join(f"T{t:>4}" for t in ths), " path")
errs = {t: [] for t in ths}
for r in recs:
    path = r["path"]
    row = []
    for t in ths:
        sel = path[0]
        for q in path[1:]:
            if q["lr"] is not None and q["lr"] >= t:
                sel = q
            else:
                break
        e = sel["mean"] - r["true"]
        errs[t].append(e)
        row.append(f"{e:+.3f}")
    name = f"{r['g']} {r['p']} {r['s']} {r['seed']}"
    print(name.ljust(34), f"{r['true']:.3f}", " ".join(f"{x:>5}" for x in row), " ",
          " ".join(f"{q['nc']}:{q['mean']:.3f}({(q['lr'] or 0):.0f})" for q in path), f"t={r['time']:.0f}")
print("max|err|".ljust(40), " ".join(f"{np.max(np.abs(errs[t])):.3f}" for t in ths))
print("rmse".ljust(40), " ".join(f"{np.sqrt(np.mean(np.square(errs[t]))):.3f}" for t in ths))
print("n>0.04".ljust(40), " ".join(f"{np.sum(np.abs(errs[t])>0.04):5d}" for t in ths))
