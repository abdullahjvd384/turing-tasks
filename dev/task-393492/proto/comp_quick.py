import sys, time, math
sys.path.insert(0, "../../../tasks/task-393492/tests"); sys.path.insert(0, "../../../tasks/task-393492/solution/evidence"); sys.path.insert(0, "../../../tasks/task-393492/solution")
import generate_data as G, discrete_comparator as C, estimate as E
name, n, what = sys.argv[1], int(sys.argv[2]), sys.argv[3]
spec = dict(G.SPECS[name]); spec["n"] = n
out = f"data_{name}_{n}"
import os
if not os.path.exists(out): G.write_dataset(spec, __import__("pathlib").Path(out))
tr = G.truth_of(spec)
for w in what.split(","):
    t0 = time.time()
    r = C.estimate(out) if w == "comp" else E.fit(out, w)
    print(w, f"{time.time()-t0:.0f}s", {k: round(math.log(r[k]/tr[k]),3) for k in tr}, flush=True)
