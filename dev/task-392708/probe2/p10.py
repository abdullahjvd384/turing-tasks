import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool


def spec(i):
    r = np.random.default_rng(15000 + i)
    K = int(3 + i % 4)
    a = float(r.uniform(3, 6))
    mx = float(r.uniform(450, 900))
    tau = float(r.uniform(240, 360))
    det = float(r.uniform(.82, .92))
    sh = float(r.uniform(.05, .18))
    M = det * K / (tau + mx)
    return dict(days=90, K=K, tau=tau, a=a, scale=mx / a, dwell=float(r.uniform(1800, 3600)), lsd=float(r.uniform(.15, .30)),
                diurnal=float(r.uniform(.2, .3)), duty=float(r.uniform(.12, .20)), det=det, nu=sh / (1 - sh) * M)


def job(i):
    import fit4
    import mg
    s = spec(i)
    d = mg.simulate(s, 1500 + i)
    t = mg.observe(d, s, 1500 + i)
    t0 = time.time()
    r = fit4.estimate(t, d["T"])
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
            mi_t = s["tau"] + s["a"] * s["scale"]
            mi_x = x["tau"] + x["a"] * x["scale"]
            print(f"#{i} K={s['K']} picked={r['K']} {'OK ' if r['K'] == s['K'] else 'BAD'} so2={r['so2']} n={nn} t={r['t']:.0f}s "
                  f"share={sh:.3f}/{x['s']:.3f} det={s['det']:.3f}/{x['d']:.3f} tau={s['tau']:.0f}/{x['tau']:.0f} "
                  f"a={s['a']:.2f}/{x['a']:.2f} cycle={mi_t:.0f}/{mi_x:.0f} lsd={s['lsd']:.2f}/{x['lsd']:.2f} "
                  f"dwell={s['dwell']:.0f}/{x['dwell']:.0f} dLL={ {k: round(v - b, 1) for k, v in sorted(r['ll'].items())} } "
                  f"so2 share={r['so2x'][0]:.2f} det={r['so2x'][1]:.2f} tau={r['so2x'][2]:.0f} a={r['so2x'][3]:.1f}")
            sys.stdout.flush()
    print("correct", ok, "of", n, "so2 correct", so)
