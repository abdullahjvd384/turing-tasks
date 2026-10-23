import sys, tempfile, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import gen5 as G, try_interior as TI, est5 as E
name = sys.argv[1]; rep = int(sys.argv[2])
spec = TI.variants()[name]; tr = G.truth(spec)
with tempfile.TemporaryDirectory() as td:
    G.write_dataset(Path(td), spec, 7_700_000 + 100 * list(TI.variants()).index(name) + rep)
    raw = np.loadtxt(Path(td) / "cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
d = E.LineList(raw[:, 1], raw[:, 2], raw[:, 3], spec["T"])
state = None
for rows in E.CANDIDATES:
    t0 = time.time()
    r = E.fit_structure(d, spec["TB"], rows, init=state)
    state = r[3]
    print(rows, "bic %.1f" % r[0], "med err %+.3f q95 err %+.3f" % (r[1] - tr["median"], r[2] - tr["q95"]),
          "theta", np.round(list(r[3]["theta"].values()), 2), "%ds" % (time.time() - t0), flush=True)
# cold start profile
r = E.fit_structure(d, spec["TB"], E.PROFILE, init=None)
print("PROFILE cold", "bic %.1f" % r[0], "med err %+.3f" % (r[1] - tr["median"]), np.round(list(r[3]["theta"].values()), 2))
