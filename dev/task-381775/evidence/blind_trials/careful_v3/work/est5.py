"""Forward selection of p components (steps/ramps) using CUSUM proposals, NPMLE G."""
import numpy as np
from scipy.special import ndtr
import est4


def pvals(r, t):
    lev = r["levels"]; c = r["c"]; wd = r["wd"]
    p = np.full_like(t, lev[0], dtype=float)
    for k in range(len(c)):
        p = p + (lev[k + 1] - lev[k]) * ndtr((t - c[k]) / wd[k])
    return p


def expected_fine(pr, r, edges):
    """expected published counts per fine bin under fit r (p at bin midpoints)."""
    fe = np.concatenate([[-np.inf], edges, [np.inf]])
    mids = np.concatenate([[edges[0] - 0.025], (edges[:-1] + edges[1:]) / 2, [edges[-1] + 0.025]])
    pm = pvals(r, mids)
    # per u-grid point m: sum_theta w_theta P(bin|theta,u_m)
    w = r["w"]
    C = ndtr(fe[None, None, :] - pr.MU[:, :, None])  # M,K,J+1
    Pb = np.diff(C, axis=2)  # M,K,J
    Gm = np.einsum("mkj,k->mj", Pb, w)  # M,J
    num = Gm * pm[None, :]
    cm = num.sum(1)
    ci = cm[pr.i0] * (1 - pr.fr) + cm[pr.i0 + 1] * pr.fr
    ic = np.bincount(pr.i0, weights=(1 - pr.fr) / ci, minlength=pr.M) + np.bincount(pr.i0 + 1, weights=pr.fr / ci, minlength=pr.M)
    return ic @ num


def proposals(pr, r, edges, O, mincount=40, ntop=2):
    E = expected_fine(pr, r, edges)
    E *= O.sum() / E.sum()
    # segments delimited by existing component centres
    cuts = np.sort(r["c"]) if len(r["c"]) else np.array([])
    J = len(O)
    binlo = np.concatenate([[-np.inf], edges])
    seg = np.searchsorted(cuts, binlo, side="right") if len(cuts) else np.zeros(J, int)
    props = []
    for g in np.unique(seg):
        idx = np.where(seg == g)[0]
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
        # ratio estimate right/left density relative to expectation
        left = o[j] / max(Ot * frac[j], 1e-9); right = (Ot - o[j]) / max(Ot * (1 - frac[j]), 1e-9)
        props.append((stat[j], edges[idx[j]], right / max(left, 1e-9)))
    props.sort(reverse=True)
    return props[:ntop]


def estimate(y, s, thresh=20.0, maxc=5, verbose=False, width=0.05):
    pr = est4.Problem(y, s)
    t = pr.t
    lo, hi = pr.tq
    edges = np.arange(np.floor(lo / width) * width, np.ceil(hi / width) * width + width / 2, width)
    O = np.bincount(np.searchsorted(edges, t, side="right"), minlength=len(edges) + 1).astype(float)
    r = pr.fit([1.0], [], [])
    if verbose:
        print(f" nc=0 ll={r['ll']:.2f} mean={r['mean']:.4f}")
    for nc in range(1, maxc + 1):
        props = proposals(pr, r, edges, O)
        best = None
        for stat, x, ratio in props:
            for w0 in (0.03, 0.5):
                # build init: insert new component at x
                cs = list(r["c"]); ws = list(r["wd"]); lev = list(r["levels"])
                pos = int(np.searchsorted(np.array(cs), x))
                ratio_c = float(np.clip(ratio, 0.15, 6.0))
                newlev = lev[:pos + 1] + [l * ratio_c for l in lev[pos:]]
                cs.insert(pos, x); ws.insert(pos, w0)
                newlev = np.array(newlev); newlev = np.clip(newlev / newlev.max(), 0.1, 1)
                r2 = pr.fit(newlev, np.array(cs), np.array(ws))
                if verbose:
                    print(f"   try x={x:.2f} w0={w0} stat={stat:.1f} ll={r2['ll']:.2f} LR={2*(r2['ll']-r['ll']):.1f} mean={r2['mean']:.4f}")
                if best is None or r2["ll"] > best["ll"]:
                    best = r2
        if best is None or 2 * (best["ll"] - r["ll"]) < thresh:
            break
        r = best
        if verbose:
            print(f" nc={nc} ll={r['ll']:.2f} mean={r['mean']:.4f} lev={np.round(r['levels'],3)} c={np.round(r['c'],3)} w={np.round(r['wd'],3)}")
    return r
