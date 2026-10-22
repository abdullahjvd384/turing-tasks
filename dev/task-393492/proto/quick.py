import sys, time, json, copy
sys.path.insert(0, "../../../tasks/task-393492/tests"); sys.path.insert(0, "../../../tasks/task-393492/solution")
import generate_data as G, estimate as E
from pathlib import Path
name = sys.argv[1]; n = int(sys.argv[2]); modes = sys.argv[3].split(",")
spec = dict(G.SPECS[name]); spec["n"] = n
out = Path(f"data_{name}_{n}"); s = G.write_dataset(spec, out); print(s, flush=True)
tr = G.truth_of(spec)
for m in modes:
    t0 = time.time(); r = E.fit(str(out), m)
    import math
    print(m, f"{time.time()-t0:.0f}s", {k: round(math.log(r[k]/tr[k]),3) for k in tr}, flush=True)
