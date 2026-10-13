"""Tully-Fisher relation calibration with full selection modelling.

Usage: python3 estimate.py --data-dir <DIR> --output <FILE>

Method (see tfcore.py): maximum penalised likelihood of the observed (cz, mag, logw) given the
measurement errors and the selection (mag <= limit, cz window), with
  * uniform space density (r^2 dr) and Gaussian peculiar velocities integrated over,
  * a free (spline log-density) population line-width function phi(eta), deconvolved from logw errors,
  * an eta-dependent Gaussian-mixture scatter distribution with E[eps | eta] = 0 exactly,
  * the normalisation computed over the full survey volume, so the cz distribution also informs
    the faint (truncated) part of the luminosity distribution.
"""
import sys
import os
import time
import json
import argparse

sys.dont_write_bytecode = True
T_START = time.time()
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(os.environ.get('TMPDIR', '/tmp'), 'numba_cache_tf'))

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfcore import TFModel  # noqa: E402

TIME_BUDGET = 470.0   # seconds of wall clock for the whole run (limit is 600)


class OutOfTime(Exception):
    pass


def write_output(path, a, b, q):
    out = dict(zero_point=float(a), slope=float(b),
               scatter_quantiles=[[float(q[i][0]), float(q[i][1])] for i in range(3)])
    tmp = path + '.tmp'
    try:
        with open(tmp, 'w') as fh:
            json.dump(out, fh)
        os.replace(tmp, path)
    except OSError:
        with open(path, 'w') as fh:
            json.dump(out, fh)
    return out


def run_fit(model, x0, maxiter, deadline):
    best = {'f': np.inf, 'x': x0.copy()}

    def fun(x):
        if time.time() > deadline:
            raise OutOfTime()
        f, g = model.objective(x)
        if np.isfinite(f) and f < best['f']:
            best['f'] = f
            best['x'] = x.copy()
        return f, g

    try:
        res = minimize(fun, x0, jac=True, method='L-BFGS-B',
                       options=dict(maxiter=maxiter, maxfun=int(maxiter * 1.5), ftol=1e-13, gtol=1e-8))
        x = res.x if (np.isfinite(res.fun) and res.fun <= best['f']) else best['x']
    except OutOfTime:
        x = best['x']
    return x, best['f']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    d = pd.read_csv(os.path.join(args.data_dir, 'galaxies.csv'))
    with open(os.path.join(args.data_dir, 'survey.json')) as fh:
        S = json.load(fh)
    cz = d['cz'].to_numpy(float)
    mag = d['mag'].to_numpy(float)
    me = d['mag_err'].to_numpy(float)
    logw = d['logw'].to_numpy(float)
    we = d['logw_err'].to_numpy(float)
    ok = np.isfinite(cz) & np.isfinite(mag) & np.isfinite(me) & np.isfinite(logw) & np.isfinite(we) & (me > 0) & (we > 0)
    cz, mag, me, logw, we = cz[ok], mag[ok], me[ok], logw[ok], we[ok]
    mlim, czmin, czmax, sigv = float(S['mag_limit']), float(S['cz_min']), float(S['cz_max']), float(S['sigma_v'])

    # crude starting values: least squares on the nearest, most complete galaxies
    Mhat = mag - (5 * np.log10(cz) + 15)
    near = cz <= np.quantile(cz, 0.15)
    b0, a0 = np.polyfit(logw[near] - 2.5, Mhat[near], 1)
    if not (np.isfinite(a0) and np.isfinite(b0)) or b0 > -1:
        a0, b0 = np.median(Mhat), -6.0
    q_fallback = [[-0.5, 0.5]] * 3
    write_output(args.output, a0, b0, q_fallback)

    deadline = T_START + TIME_BUDGET
    common = dict(mlim=mlim, czmin=czmin, czmax=czmax, sigv=sigv)

    # stage 1: single Gaussian scatter, coarse eta dependence -> good start for a, b, phi, width
    m1 = TFModel(cz, mag, me, logw, we, K=1, nb=6, **common)
    x1 = m1.init(a0, b0, sd0=(0.5,))
    x1, f1 = run_fit(m1, x1, 300, T_START + 0.35 * TIME_BUDGET)
    P1 = m1.unpack(x1)
    try:
        q1 = m1.quantiles(x1)
        write_output(args.output, P1['a'][0], P1['b'][0], q1)
    except Exception:
        pass

    # stage 2: flexible model
    K, nb = 3, 20
    m2 = TFModel(cz, mag, me, logw, we, K=K, nb=nb, **common)
    x2 = m2.init(P1['a'][0], P1['b'][0])
    P2 = m2.unpack(x2)
    P2['gam'] = P1['gam'] if m2.nbphi == m1.nbphi and m2.J == m1.J else P2['gam']
    s1 = float(np.median(m1.B @ P1['s'][0]))  # log sd of stage-1 Gaussian
    P2['s'] = np.tile((s1 + np.log(np.array([0.6, 1.0, 1.8])))[:, None], (1, nb))
    P2['al'] = np.tile(np.array([-1.0, -2.0])[:, None], (1, nb))
    x2 = m2.pack(P2)
    x2, f2 = run_fit(m2, x2, 2500, deadline)
    P = m2.unpack(x2)
    a, b = P['a'][0], P['b'][0]
    q = m2.quantiles(x2)
    if not (np.isfinite(a) and np.isfinite(b) and np.all(np.isfinite(q))):
        a, b, q = P1['a'][0], P1['b'][0], m1.quantiles(x1)
    write_output(args.output, a, b, q)


if __name__ == '__main__':
    main()
