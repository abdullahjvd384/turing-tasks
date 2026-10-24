import sys
import time
from gen import simulate
from est import fit_hmm, pooled_logit, wooldridge

cases = [("normal", "switch2", 1.2, 0.7, 0.03, 0.04), ("bimodal", "twoscale", 0.9, 0.6, 0.05, 0.02),
         ("skew", "ar15", 1.5, 0.8, 0.02, 0.05), ("points3", "skewjump", 1.0, 0.5, 0.04, 0.03)]
sel = [int(a) for a in sys.argv[1:]] or range(len(cases))
for ci in sel:
    ak, wk, g, b, e0, e1 = cases[ci]
    R, X, S, tr = simulate(100 + ci, 3000, 24, g, b, e0, e1, ak, wk)
    print("CASE", ci, ak, wk, {k: round(v, 4) for k, v in tr.items()}, "rep-mean", R.mean().round(3), flush=True)
    for name, f in [("pooled", lambda: pooled_logit(R, X)), ("wooldridge", lambda: wooldridge(R, X)),
                    ("noW", lambda: fit_hmm(R, X, J=1)), ("noMis", lambda: fit_hmm(R, X, J=6, misclass=False)),
                    ("oracle6", lambda: fit_hmm(R, X, J=6))]:
        t0 = time.time(); r = f()
        extra = {k: round(float(v), 3) for k, v in r.items() if k in ('e0', 'e1', 'beta', 'it')}
        print(f"  {name:10s} gamma {r['gamma']:+.3f} (err {r['gamma']-g:+.3f})  delta {r['delta']:.4f} "
              f"(err {r['delta']-tr['delta']:+.4f})  {time.time()-t0:.0f}s", extra, flush=True)
