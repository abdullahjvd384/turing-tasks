"""Structure search on top of pjg: forward selection over components by BIC, with coupled blocks."""
import numpy as np
import pjg


def _fit_from(x, comps, th0, maxiter, min_dwell):
    m = pjg.Model(x, comps)
    r = m.fit(th0, maxiter=maxiter, min_dwell=min_dwell)
    return m, r


def greedy(x, allow_coupled=True, max_comp=7, min_dwell=2.0, dwell_inits=(6.0, 60.0, 600.0),
           short=30, full=300, verbose=False, pen=1.0):
    n = len(x)
    th, ll = pjg.gpd0(x)
    cur = dict(theta=th, ll=ll, comps=[], bic=-2 * ll + pen * 2 * np.log(n))
    trace = [(0, float(th[0]), ll, "gpd")]
    while len(cur["comps"]) < max_comp:
        cands = []
        # independent binary component
        for d0 in dwell_inits:
            comps = cur["comps"] + [pjg.Redraw(2)]
            th0 = np.concatenate([cur["theta"], comps[-1].init(d0)])
            th0[1] -= 0.25
            m, r = _fit_from(x, comps, th0, short, min_dwell)
            cands.append((r.fun, comps, r.x, "redraw%g" % d0))
        # a coupled type x fast block (at most one)
        if allow_coupled and not any(isinstance(c, pjg.Coupled) for c in cur["comps"]):
            for td, fds in ((100.0, (4.0, 20.0)), (300.0, (6.0, 40.0))):
                comps = cur["comps"] + [pjg.Coupled(2, 3)]
                th0 = np.concatenate([cur["theta"], comps[-1].init(td, fds)])
                th0[1] -= 0.6
                m, r = _fit_from(x, comps, th0, short, min_dwell)
                cands.append((r.fun, comps, r.x, "coupled%g" % td))
        cands.sort(key=lambda c: c[0])
        best = None
        for fun, comps, x0, tag in cands[:2]:
            m, r = _fit_from(x, comps, x0, full, min_dwell)
            bic = 2 * r.fun + pen * m.npar() * np.log(n)
            if verbose:
                print("  cand %s: xi %.4f ll %.2f bic %.1f %s" % (tag, r.x[0], -r.fun, bic, m.describe(r.x)), flush=True)
            if best is None or bic < best[0]:
                best = (bic, comps, r.x, -r.fun, tag, m)
        trace.append((len(best[1]), float(best[2][0]), best[3], best[4]))
        if verbose:
            print("stage %d: %s xi %.4f ll %.2f bic %.1f" % (len(best[1]), best[4], best[2][0], best[3], best[0]), flush=True)
        if best[0] < cur["bic"]:
            cur = dict(theta=best[2], ll=best[3], comps=best[1], bic=best[0])
        else:
            break
    m = pjg.Model(x, cur["comps"])
    cur["xi"] = float(cur["theta"][0])
    cur["trace"] = trace
    cur["desc"] = m.describe(cur["theta"]) if cur["comps"] else []
    return cur


def fixed(x, comps, inits, min_dwell=2.0, maxiter=300):
    """fit a fixed structure from several initialisations; inits = list of parameter blocks per comp"""
    th, ll = pjg.gpd0(x)
    best = None
    m = pjg.Model(x, comps)
    for blocks in inits:
        th0 = np.concatenate([th] + list(blocks))
        th0[1] -= sum(0.25 * (c.K - 1) if isinstance(c, pjg.Redraw) else 0.0 for c in comps)
        r = m.fit(th0, maxiter=maxiter, min_dwell=min_dwell)
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), -best.fun, m.describe(best.x)


def agent_a2(x):
    c = [pjg.Redraw(5), pjg.Redraw(5)]
    return fixed(x, c, [(c[0].init(300, 0.3), c[1].init(6, 0.3)), (c[0].init(60, 0.3), c[1].init(5, 0.3))])


def agent_a3(x):
    c = [pjg.Redraw(4), pjg.Redraw(4), pjg.Redraw(4)]
    return fixed(x, c, [(c[0].init(2000, 0.3), c[1].init(150, 0.3), c[2].init(6, 0.3)),
                        (c[0].init(500, 0.3), c[1].init(40, 0.3), c[2].init(5, 0.3))])


def agent_a2ar(x):
    c = [pjg.AR(7), pjg.AR(7)]
    return fixed(x, c, [(c[0].init(0.995, 0.3, 0.15), c[1].init(0.8, 0.8, 0.2)),
                        (c[0].init(0.98, 0.3, 0.15), c[1].init(0.6, 0.8, 0.25))])
