"""Time split of one estimator module's sweep stages (host profile). usage: python prof.py MODULE DATA SWEEPS"""
import sys, time, importlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks/task-381775/solution")); sys.path.insert(0, str(ROOT / "tasks/task-381775/solution/evidence"))
m = importlib.import_module(sys.argv[1])
T = {}
for name in ("move_taus", "sample_labels", "ffbs", "all_lams", "minimize"):
    f = getattr(m, name)
    def wrap(*a, _f=f, _n=name, **k):
        t = time.perf_counter(); r = _f(*a, **k); T[_n] = T.get(_n, 0) + time.perf_counter() - t; return r
    setattr(m, name, wrap)
m.fit(sys.argv[2], sweeps=int(sys.argv[3]))      # warm-up (compile)
T.clear(); t0 = time.perf_counter()
m.fit(sys.argv[2], sweeps=int(sys.argv[3]))
tot = time.perf_counter() - t0
print(sys.argv[1], "total %.1f s" % tot, {k: round(v, 1) for k, v in T.items()}, "other %.1f" % (tot - sum(T.values())))
