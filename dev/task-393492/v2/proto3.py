"""usage: python proto3.py gen <base> | fit <base> <het> <trig 0/1>"""
import json, math, os, sys, time
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
from pathlib import Path
sys.path.insert(0, "../../../tasks/task-393492/tests"); sys.path.insert(0, "../../../tasks/task-393492/solution")
import generate_data as G
if sys.argv[1] == "gen":
    for b in sys.argv[2:]:
        print(b, G.write_dataset(G.SPECS[b], Path(f"data3/{b}")))
    sys.exit()
import estimate as E
base, het, trig = sys.argv[2], sys.argv[3], bool(int(sys.argv[4]))
t0 = time.time()
r = E.fit(f"data3/{base}", het=het, trig=trig)
tr = G.truth_of(G.SPECS[base])
row = dict(base=base, het=het, trig=trig, seconds=round(time.time() - t0), err={k: round(math.log(r[k] / tr[k]), 3) for k in tr})
print(json.dumps(row), flush=True)
open("proto_c.jsonl", "a").write(json.dumps(row) + "\n")
