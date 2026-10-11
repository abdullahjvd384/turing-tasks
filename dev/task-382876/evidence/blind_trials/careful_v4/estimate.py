#!/usr/bin/env python3
"""Estimate the median and 95th percentile of the incubation-period distribution
from a line list of exported cases.

Usage: python3 estimate.py --data-dir <DIR> --output <FILE>
"""
import argparse, json, os, sys, time
import warnings

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')

import numpy as np
from inc_core import Model, load


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def fit(a, b, o, T, TB, rmode, inc, **kw):
    M = Model(a, b, o, T, TB, rmode=rmode, inc=inc, **kw)
    x = M.fit()
    f = float(M.res.fun)
    q = M.quantiles(x)
    nll = float(M.negll(x)[0])
    if not (np.isfinite(f) and np.all(np.isfinite(q))):
        f = nll = np.inf
    return dict(f=f, nll=nll, q=q, rmode=rmode, inc=inc)


def estimate(a, b, o, T, TB):
    t0 = time.time()
    n = len(a)
    # 1. relative-risk structure: none vs arrival/departure-day effects vs two days at each end
    E = fit(a, b, o, T, TB, 'edges', 'gb2')
    N = fit(a, b, o, T, TB, 'none', 'gb2')
    d1 = N['f'] - E['f']
    log(f'edges vs none: gain {d1:.2f}  q_edges={np.round(E["q"], 3)} q_none={np.round(N["q"], 3)}  t={time.time()-t0:.0f}s')
    if not np.isfinite(E['f']) or d1 < 7.0:
        rm, base = 'none', N
    else:
        E2 = fit(a, b, o, T, TB, 'edges2', 'gb2')
        d2 = E['f'] - E2['f']
        log(f'edges2 vs edges: gain {d2:.2f}  q_edges2={np.round(E2["q"], 3)}  t={time.time()-t0:.0f}s')
        if np.isfinite(E2['f']) and d2 > np.log(n):
            rm, base = 'edges2', E2
        else:
            rm, base = 'edges', E
    # 2. incubation family: GB2 vs generalized gamma (AIC); a penalized log-spline density replaces
    #    them when it fits much better (multimodal / non-standard shapes)
    G = fit(a, b, o, T, TB, rm, 'gg')
    par = base if base['f'] + 1.0 < G['f'] else G
    log(f'r={rm}: gb2 f={base["f"]:.2f} q={np.round(base["q"], 3)} | gg f={G["f"]:.2f} q={np.round(G["q"], 3)}  t={time.time()-t0:.0f}s')
    S = fit(a, b, o, T, TB, rm, 'spline', spline_lam=10.0)
    gap = par['f'] - S['nll']
    log(f'spline q={np.round(S["q"], 3)} gap={gap:.2f}  t={time.time()-t0:.0f}s')
    if np.isfinite(S['nll']) and (gap > 25.0 or not np.isfinite(par['f'])):
        q = np.array(S['q'])
    else:
        q = np.array(par['q'])
    return float(q[0]), float(q[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    a, b, o, T, TB = load(args.data_dir)
    med, q95 = estimate(a, b, o, T, TB)
    with open(args.output, 'w') as fh:
        json.dump({'median': med, 'q95': q95}, fh)
    log(json.dumps({'median': med, 'q95': q95}))


if __name__ == '__main__':
    main()
