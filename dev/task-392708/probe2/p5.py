import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
def spec(i):
    r = np.random.default_rng(9000 + i)
    return dict(days=30, K=int(3 + i % 5), tau=float(r.uniform(180, 360)), a=float(r.uniform(3, 6)), scale=0., dwell=float(r.uniform(1800, 3600)),
                lsd=float(r.uniform(.3, .5)), diurnal=float(r.uniform(.2, .3)), det=float(r.uniform(.82, .92)), nu=float(r.uniform(.0005, .0015)), mx=float(r.uniform(350, 700)))
def job(i):
    import mg, so2
    s = spec(i); s["scale"] = s["mx"] / s["a"]
    d = mg.simulate(s, 800 + i); t = mg.observe(d, s, 800 + i)
    t0 = time.time()
    res = so2.fit(t, d["T"], range(2, 11))
    b = min(res, key=lambda k: res[k][0])
    return i, s, len(t), b, {k: round(v[0] - res[b][0], 1) for k, v in res.items()}, res[b][1], time.time() - t0, s["nu"] * d["T"] / len(t)
if __name__ == "__main__":
    ok = 0; n = 0
    with Pool(4) as pool:
        for i, s, nn, b, sc, x, dt, share in pool.imap(job, range(20)):
            ok += b == s["K"]; n += 1
            print(f"#{i} K={s['K']} picked={b} {'OK ' if b==s['K'] else 'BAD'} n={nn} share={share:.2f}/{x[0]:.2f} det={s['det']:.2f}/{x[1]:.2f} tau={s['tau']:.0f}/{x[2]:.0f} a={s['a']:.1f}/{x[3]:.1f} t={dt:.0f}s dSSE={ {k:v for k,v in sc.items() if abs(k-s['K'])<=2} }"); sys.stdout.flush()
    print("correct", ok, "of", n)
