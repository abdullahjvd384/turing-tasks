import argparse, json, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data-dir'); ap.add_argument('--output')
    A = ap.parse_args()
    d = pd.read_csv(A.data_dir + '/galaxies.csv'); S = json.load(open(A.data_dir + '/survey.json'))
    lim, sv = S['mag_limit'], S['sigma_v']
    cz = d.cz.values; m = d.mag.values; me = d.mag_err.values; w = d.logw.values; we = d.logw_err.values
    gx, gw = np.polynomial.hermite_e.hermegauss(9); gw = gw / gw.sum()
    def rnodes(c):
        r = np.maximum(c[:, None] + sv * gx[None, :], 1.0)
        lw = np.log(gw)[None, :] + 2 * np.log(r)
        lw -= logsumexp(lw, axis=1, keepdims=True)
        return 5 * np.log10(r) + 15, lw
    mu = (5*np.log10(cz)+15)[:, None]; lwr = np.zeros((len(cz),1)); vv = (5/np.log(10)*sv/cz)**2
    K = 21; u = np.linspace(-3.5, 3.5, K)
    eg = w[:, None] + we[:, None] * u[None, :]   # N x K eta nodes
    lgu = -0.5 * u**2 - np.log(we)[:, None] - 0.5*np.log(2*np.pi)  # N(eta_obs|eta) density
    du = u[1] - u[0]
    czg = np.linspace(cz.min(), cz.max(), 60); mug, lwg = rnodes(czg)
    etg = np.linspace(w.min() - 0.15, w.max() + 0.15, 300); det = etg[1] - etg[0]
    mem = me.mean()
    icz = np.clip(np.searchsorted(czg, cz) - 1, 0, len(czg) - 2); fcz = (cz - czg[icz]) / (czg[1]-czg[0])

    def unpack(p):
        a, b = p[0], p[1]
        lt = p[2] + p[3]*(etg-2.5); wt = 1/(1+np.exp(-lt))      # weight comp1 (on etg)
        return a, b
    def scat(p, eta):
        x = eta - 2.5
        wt = 1/(1+np.exp(-(p[2] + p[3]*x)))
        d1 = p[4] + p[5]*x
        s1 = np.exp(p[6] + p[7]*x); s2 = np.exp(p[8] + p[9]*x)
        d2 = -wt*d1/(1-wt)
        return wt, d1, s1, d2, s2
    def phi(p, eta):  # log line-width function, 3-gaussian mixture
        q = p[10:]; ws = np.exp(q[0:3]); ws /= ws.sum()
        out = [np.log(ws[j]) - 0.5*((eta-q[3+j])/np.exp(q[6+j]))**2 - q[6+j] for j in range(3)]
        return logsumexp(np.array(out), axis=0)
    def mixlog(p, eta, resid, ev):  # log density of resid; resid, eta broadcast
        wt, d1, s1, d2, s2 = scat(p, eta)
        v1 = s1**2 + ev; v2 = s2**2 + ev
        l1 = np.log(wt) - 0.5*(resid-d1)**2/v1 - 0.5*np.log(2*np.pi*v1)
        l2 = np.log(1-wt) - 0.5*(resid-d2)**2/v2 - 0.5*np.log(2*np.pi*v2)
        return np.logaddexp(l1, l2)
    def mixcdf(p, eta, x, ev):
        wt, d1, s1, d2, s2 = scat(p, eta)
        return wt*ndtr((x-d1)/np.sqrt(s1**2+ev)) + (1-wt)*ndtr((x-d2)/np.sqrt(s2**2+ev))
    def nll(p):
        a, b = p[0], p[1]
        if np.any(np.abs(p[6:10]) > 5): return 1e10
        # numerator: N x K x R
        Mabs = m[:, None, None] - mu[:, None, :]
        resid = Mabs - (a + b*(eg[:, :, None]-2.5))
        ld = mixlog(p, eg[:, :, None], resid, (me**2+vv)[:, None, None])
        ld = logsumexp(ld + lwr[:, None, :], axis=2)            # N x K
        lp = phi(p, eg)
        num = logsumexp(ld + lp + lgu, axis=1) + np.log(we*du)
        # denominator per cz grid
        x = lim - mug[:, None, :] - (a + b*(etg[None, :, None]-2.5))
        F = mixcdf(p, etg[None, :, None], x, mem**2)
        Fr = np.sum(F*np.exp(lwg)[:, None, :], axis=2)              # G x E
        den = np.log(np.sum(Fr*np.exp(phi(p, etg))[None, :], axis=1)*det + 1e-300)
        dl = den[icz]*(1-fcz) + den[icz+1]*fcz
        return -(num - dl).sum()
    # init: ordinary fit
    Mo = m - (5*np.log10(cz)+15)
    bb, aa = np.polyfit(w-2.5, Mo, 1)
    sd = np.std(Mo - aa - bb*(w-2.5))
    p0 = np.array([aa, bb, 0., 0., 0., 0., np.log(sd), 0., np.log(sd*1.5), 0.,
                   0, 0, 0, np.mean(w)-0.15, np.mean(w), np.mean(w)+0.15, np.log(np.std(w))-0.5, np.log(np.std(w))-0.5, np.log(np.std(w))-0.5])
    p0[4] = 0.1
    import time; T0 = time.time(); best = [np.inf, p0.copy(), 0]
    class Stop(Exception): pass
    def f(p):
        v = nll(p); best[2] += 1
        if v < best[0]: best[0], best[1] = v, p.copy()
        if time.time() - T0 > 420: raise Stop()
        return v
    try:
        r = minimize(f, p0, method='L-BFGS-B', options={'maxiter': 3000, 'maxfun': 30000}); msg = r.message
    except Stop: msg = 'timeout'
    p = best[1]
    qs = []
    xs = np.linspace(-5, 5, 20001)
    for e in [2.35, 2.55, 2.75]:
        c = mixcdf(p, np.array(e), xs, 0.0)
        qs.append([float(np.interp(0.1, c, xs)), float(np.interp(0.9, c, xs))])
    out = {'zero_point': float(p[0]), 'slope': float(p[1]), 'scatter_quantiles': qs}
    json.dump(out, open(A.output, 'w'))
    import sys; print(best[0], best[2], msg, time.time()-T0, out, file=sys.stderr)
main()
