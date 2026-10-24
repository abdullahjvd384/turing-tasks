"""controls.py compute with wall time recorded."""
import sys, time, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controls as C
m, out, d = sys.argv[1], sys.argv[2], sys.argv[3]
fp = C.fingerprint(d)                      # hash the input BEFORE the fit (the file must not change under it)
t0 = time.time()
r = C.COMPUTE[m](d)
assert C.fingerprint(d) == fp, "input changed during the computation"
rec = {"method": m, "dir": os.path.basename(os.path.normpath(d)), "fp": fp,
       **{k: float(r[k]) for k in C.KEYS}, "seconds": round(time.time() - t0, 1)}
with open(out, "a") as fh:
    fh.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
