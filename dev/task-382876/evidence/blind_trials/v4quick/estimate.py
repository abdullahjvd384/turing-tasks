import argparse, json, os
import numpy as np, pandas as pd
from scipy.optimize import minimize

NK = 22                     # free knots at x=0..21 (knot 22 fixed at 0, but density below 21 by restriction)
DX = 0.01
XG = np.arange(0, 22 + 1e-9, DX)
NJ = 23                     # onset lag j = 0..22

def build():
    xs = np.arange(NK + 1)
    B = np.zeros((XG.size, NK))
    for i in range(NK):
        B[:, i] = np.clip(1 - np.abs(XG - xs[i]), 0, None)
    tw = np.full(XG.size, DX); tw[0] = tw[-1] = DX / 2
    W = np.array([np.clip(1 - np.abs(XG - j), 0, None) for j in range(NJ)]) * tw
    M = W @ B
    z = tw @ B
    return B, M, z, tw

def main():
    p = argparse.ArgumentParser(); p.add_argument('--data-dir'); p.add_argument('--output'); a = p.parse_args()
    df = pd.read_csv(os.path.join(a.data_dir, 'cases.csv'))
    st = json.load(open(os.path.join(a.data_dir, 'study.json')))
    T = int(st['study_end_day']); TB = int(st['last_departure_day'])
    grp = df.groupby(['arrival', 'departure', 'onset']).size().reset_index(name='n')
    A = grp.arrival.values; D = grp.departure.values; O = grp.onset.values; n = grp.n.values.astype(float)
    S = int((D - A).max()) + 1
    kk = A[:, None] + np.arange(S)[None, :]
    valid = kk <= D[:, None]
    kc = np.clip(kk, 0, TB)
    da = np.minimum(kk - A[:, None], 6); dd = np.clip(D[:, None] - kk, 0, 6)
    lag = O[:, None] - kk
    lagok = valid & (lag >= 0) & (lag < NJ)
    lagc = np.clip(lag, 0, NJ - 1)
    rem = np.clip(T - kk, -1, NJ - 1) + 1     # index into G (G[0]=0)
    NL = TB + 1
    B, M, z, tw = build()
    lam_pen = 30.0
    th_pen = 0.01
    RRPEN = 1e4
    UPEN = 1e3
    RQPEN = float(os.environ.get('RQPEN', '10'))
    MODE = [None]

    def split(x):
        return x[:NK], x[NK:NK + NL], np.append(x[NK + NL:NK + NL + 6], 0.0), np.append(x[NK + NL + 6:], 0.0)

    def fg(x):
        th, ll, r, q = split(x)
        e = np.exp(th); Z = z @ e
        g = M @ e / Z
        G = np.concatenate([[0.0], np.cumsum(g)])
        lw = ll[kc] + r[da] + q[dd]
        w = np.exp(lw - lw.max()) * valid
        gl = np.where(lagok, g[lagc], 0.0)
        Gr = G[rem]
        num = (w * gl).sum(1) + 1e-300; den = (w * Gr).sum(1)
        v = -(n * (np.log(num) - np.log(den))).sum()
        # grads
        cn = n / num; cd = n / den
        dlw = -(w * (gl * cn[:, None] - Gr * cd[:, None]))
        dg = np.zeros(NJ); np.add.at(dg, lagc[lagok], -(w * cn[:, None])[lagok])
        dG = np.zeros(NJ + 1); np.add.at(dG, rem[valid], (w * cd[:, None])[valid])
        dg += np.cumsum(dG[::-1])[::-1][1:]
        de = (M.T @ dg) / Z - (dg @ g) * z / Z
        dth = de * e
        dll = np.zeros(NL); np.add.at(dll, kc[valid], dlw[valid])
        dr = np.zeros(7); np.add.at(dr, da[valid], dlw[valid])
        dq = np.zeros(7); np.add.at(dq, dd[valid], dlw[valid])
        # penalties
        d2 = np.diff(ll, 2); v += lam_pen * (d2 ** 2).sum()
        dll += lam_pen * 2 * (np.convolve(d2, [1, -2, 1]))
        t2 = np.diff(th, 2); v += th_pen * (t2 ** 2).sum()
        dth += th_pen * 2 * np.convolve(t2, [1, -2, 1])
        if MODE[0] is not None:
            fk = e / Z
            dfk = np.diff(fk)
            sgn = np.where(np.arange(NK - 1) < MODE[0], -1.0, 1.0)  # want sgn*dfk <= 0
            vu = np.maximum(sgn * dfk, 0)
            v += UPEN * (vu ** 2).sum()
            gd = UPEN * 2 * vu * sgn
            gf = np.zeros(NK); gf[1:] += gd; gf[:-1] -= gd
            dth += (gf / Z - (gf @ fk) * z / Z) * e
        for vec, dv in ((r, dr), (q, dq)):
            c2 = np.diff(vec, 2); v += RQPEN * (c2 ** 2).sum()
            dv += RQPEN * 2 * np.convolve(c2, [1, -2, 1])
        # relative-risk range constraint: max/min <= 20
        LR = r[:, None] + q[None, :]
        diff = LR.ravel()[:, None] - LR.ravel()[None, :] - np.log(20.0)
        viol = np.maximum(diff, 0)
        v += RRPEN * (viol ** 2).sum()
        gv = RRPEN * 2 * viol
        gL = (gv.sum(1) - gv.sum(0)).reshape(7, 7)
        dr += gL.sum(1); dq += gL.sum(0)
        return v, np.concatenate([dth, dll, dr[:6], dq[:6]])

    best = None
    for mu in (4.0, 7.0):
        x0 = np.zeros(NK + NL + 12)
        x0[:NK] = -0.5 * ((np.arange(NK) - mu) / 3.0) ** 2
        x0[NK:NK + NL] = 0.15 * np.arange(NL)
        res = minimize(fg, x0, jac=True, method='L-BFGS-B', options={'maxiter': 5000, 'maxfun': 20000})
        if best is None or res.fun < best.fun:
            best = res
    free = best
    m0 = int(np.argmax(free.x[:NK]))
    best = None
    for m in [m0]:
        MODE[0] = m
        res = minimize(fg, free.x, jac=True, method='L-BFGS-B', options={'maxiter': 5000, 'maxfun': 20000})
        if best is None or res.fun < best.fun:
            best = res
    th = best.x[:NK]
    f = B @ np.exp(th); f /= tw @ f
    F = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * DX)])
    med = float(np.interp(0.5, F, XG)); q95 = float(np.interp(0.95, F, XG))
    with open(a.output, 'w') as fh:
        json.dump({'median': med, 'q95': q95}, fh)
    print(best.fun, best.nit, med, q95)

if __name__ == '__main__':
    main()
