import numpy as np, time
from scipy.special import ndtr
import selmod4 as selmod3
from selmod4 import pvals


def expected_fine(m, r, edges):
    fe = np.concatenate([[-np.inf], edges, [np.inf]])
    h = edges[1] - edges[0]
    mids = np.concatenate([[edges[0] - h / 2], (edges[:-1] + edges[1:]) / 2, [edges[-1] + h / 2]])
    pm = pvals(r, mids)
    w = r["w"]
    num = np.empty((m.M, len(fe) - 1))
    for i in range(m.M):
        C = ndtr(fe[None, :] - m.MU[i][:, None])
        num[i] = (w @ np.diff(C, axis=1)) * pm
    ci = m.interp(num.sum(1))
    ic = m.scatter(1 / ci)
    return ic @ num


def proposals(m, r, edges, O, mincount=40, ntop=2):
    E = expected_fine(m, r, edges)
    E *= O.sum() / E.sum()
    cuts = np.sort([cp["c"] for cp in r["comps"]])
    binlo = np.concatenate([[-np.inf], edges])
    seg = np.searchsorted(cuts, binlo, side="right") if len(cuts) else np.zeros(len(O), int)
    props = []
    for gidx in np.unique(seg):
        idx = np.where(seg == gidx)[0]
        if len(idx) < 2:
            continue
        o = np.cumsum(O[idx])[:-1]; e = np.cumsum(E[idx])[:-1]
        Ot = O[idx].sum(); Et = E[idx].sum()
        frac = e / Et
        var = Ot * frac * (1 - frac)
        ok = (o >= mincount) & (Ot - o >= mincount)
        if not ok.any():
            continue
        dev = o - Ot * frac
        stat = np.where(ok, dev ** 2 / np.maximum(var, 1e-9), 0)
        j = int(np.argmax(stat))
        left = o[j] / max(Ot * frac[j], 1e-9); right = (Ot - o[j]) / max(Ot * (1 - frac[j]), 1e-9)
        props.append((float(stat[j]), float(edges[idx[j]]), float(right / max(left, 1e-9))))
    props.sort(reverse=True)
    return props[:ntop]


def insert(r, x, kind, w0, ratio):
    comps = [dict(cp) for cp in r["comps"]]
    lev = list(r["levels"])
    pos = int(np.searchsorted(np.array([cp["c"] for cp in comps]), x))
    newlev = lev[:pos + 1] + [l * ratio for l in lev[pos:]]
    comps.insert(pos, dict(kind=kind, c=float(x), w=float(w0)))
    newlev = np.array(newlev); newlev = np.clip(newlev / newlev.max(), 0.1, 1)
    return newlev, comps


def run(y, s, maxc=4, thresh=0.0, verbose=False, width=0.05, ntop=2, tlimit=None, screen_iter=150, nrefine=2):
    t0 = time.time()
    m = selmod3.Model(y, s)
    lo, hi = m.tq
    edges = np.arange(np.floor(lo / width) * width, np.ceil(hi / width) * width + width / 2, width)
    O = np.bincount(np.searchsorted(edges, m.t, side="right"), minlength=len(edges) + 1).astype(float)
    r = m.fit(np.array([1.0]), [])
    path = [dict(nc=0, ll=r["ll"], mean=r["mean"], lr=None, r=r)]
    if verbose:
        print(f" nc=0 ll={r['ll']:.2f} mean={r['mean']:.4f}", flush=True)
    for nc in range(1, maxc + 1):
        props = proposals(m, r, edges, O, ntop=ntop)
        cands = []
        for stat, x, ratio in props:
            rc = float(np.clip(ratio, 0.2, 5.0))
            for kind, w0, ra in [("step", 0.0, rc), ("ramp", 0.4, rc), ("lin", 0.5, rc), ("lin", 1.2, float(np.clip(rc ** 1.5, 0.1, 10)))]:
                lev, comps = insert(r, x, kind, w0, ra)
                r2 = m.fit(lev, comps, g=r["g"], maxiter=screen_iter, ftol=1e-9)
                cands.append(r2)
                if verbose:
                    print(f"   screen {kind} x={x:.2f} w0={w0} ratio={ra:.2f} stat={stat:.1f} ll={r2['ll']:.2f} LR={2*(r2['ll']-r['ll']):.1f} mean={r2['mean']:.4f}", flush=True)
        cands.sort(key=lambda q: -q["ll"])
        best = None
        for q in cands[:nrefine]:
            q2 = m.refit(q)
            if verbose:
                cs = ' '.join(f"{cp['kind'][0]}{cp['c']:.2f}/{cp['w']:.2f}" for cp in q2['comps'])
                print(f"   refit ll={q2['ll']:.2f} LR={2*(q2['ll']-r['ll']):.1f} mean={q2['mean']:.4f} {cs}", flush=True)
            if best is None or q2["ll"] > best["ll"]:
                best = q2
        if best is None:
            break
        lr = 2 * (best["ll"] - r["ll"])
        if lr < thresh:
            break
        r = best
        path.append(dict(nc=nc, ll=r["ll"], mean=r["mean"], lr=lr, r=r))
        if verbose:
            cs = ' '.join(f"{cp['kind'][0]}{cp['c']:.2f}/{cp['w']:.2f}" for cp in r['comps'])
            print(f" nc={nc} ll={r['ll']:.2f} LR={lr:.1f} mean={r['mean']:.4f} lev={np.round(r['levels'],3)} {cs} t={time.time()-t0:.0f}", flush=True)
    return path, m
