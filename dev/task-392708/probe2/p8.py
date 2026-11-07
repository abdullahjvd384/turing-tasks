import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool


def spec(i):
    r = np.random.default_rng(12000 + i)
    K = int(3 + i % 5)
    a = float(r.uniform(3, 6))
    mx = float(r.uniform(350, 700))
    tau = float(r.uniform(180, 360))
    det = float(r.uniform(.82, .92))
    sh = float(r.uniform(.05, .18))
    M = det * K / (tau + mx)
    return dict(days=60, K=K, tau=tau, a=a, scale=mx / a, dwell=float(r.uniform(1800, 3600)), lsd=float(r.uniform(.3, .5)),
                diurnal=float(r.uniform(.2, .3)), det=det, nu=sh / (1 - sh) * M)


def job(i):
    import mg
    import fit3
    s = spec(i)
    d = mg.simulate(s, 1200 + i)
    t = mg.observe(d, s, 1200 + i)
    t0 = time.time()
    r = fit3.estimate(t, d["T"], range(max(2, s["K"] - 2), s["K"] + 3))
    r["t"] = time.time() - t0
    return i, s, len(t), r, s["nu"] * d["T"] / len(t)


if __name__ == "__main__":
    ok = so = n = 0
    with Pool(4) as pool:
        for i, s, nn, r, sh in pool.imap_unordered(job, range(int(sys.argv[1]))):
            ok += r["K"] == s["K"]
            so += r["so2"] == s["K"]
            n += 1
            x = r["x"]
            b = max(r["ll"].values())
            near = {k: round(v - b, 1) for k, v in sorted(r["ll"].items()) if abs(k - s["K"]) <= 2}
            print(f"#{i} K={s['K']} picked={r['K']} {'OK ' if r['K'] == s['K'] else 'BAD'} so2={r['so2']} n={nn} t={r['t']:.0f}s "
                  f"share={sh:.2f}/{x['s']:.2f} det={s['det']:.2f}/{x['d']:.2f} tau={s['tau']:.0f}/{x['tau']:.0f} "
                  f"a={s['a']:.1f}/{x['a']:.1f} scale={s['scale']:.0f}/{x['scale']:.0f} lsd={s['lsd']:.2f}/{x['lsd']:.2f} "
                  f"dwell={s['dwell']:.0f}/{x['dwell']:.0f} dLL={near}")
            sys.stdout.flush()
    print("correct", ok, "of", n, "so2 correct", so)
