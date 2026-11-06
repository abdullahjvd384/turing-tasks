import os, sys, time, json
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from p5 import spec
def job(i):
    import mg, fit2
    s = spec(i); s["scale"] = s["mx"] / s["a"]
    d = mg.simulate(s, 800 + i); t = mg.observe(d, s, 800 + i)
    t0 = time.time()
    r = fit2.estimate(t, d["T"])
    r["t"] = time.time() - t0
    return i, s, len(t), r, s["nu"] * d["T"] / len(t)
if __name__ == "__main__":
    ok = n = 0
    with Pool(4) as pool:
        for i, s, nn, r, share in pool.imap_unordered(job, range(int(sys.argv[1]))):
            ok += r["K"] == s["K"]; n += 1; x = r["x"]; b = max(r["fin"].values())
            print(f"#{i} K={s['K']} picked={r['K']} {'OK ' if r['K']==s['K'] else 'BAD'} n={nn} t={r['t']:.0f}s evals={r['nev']} share={share:.2f}/{x['s']:.2f} det={s['det']:.2f}/{x['d']:.2f} tau={s['tau']:.0f}/{x['tau']:.0f} a={s['a']:.1f}/{x['a']:.1f} lsd={s['lsd']:.2f}/{x['lsd']:.2f} dwell={s['dwell']:.0f}/{x['dwell']:.0f} dLL={ {k: round(v-b,1) for k,v in sorted(r['fin'].items())} }"); sys.stdout.flush()
    print("correct", ok, "of", n)
