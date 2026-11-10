"""Probe SEM: #393492's latent decision structure + cause-dependent impact (B0 for trades of exogenous decisions,
B1 for trades of evoked decisions). --pooled: one matrix (#393492's model)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit
from scipy.optimize import minimize
sp_ = importlib.util.spec_from_file_location("e393", str(Path(__file__).resolve().parents[3] / "tasks/task-393492/solution/estimate.py"))
e = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(e)
D, L_CUT, DAY, DT, K, Q, LOG_RANGE, W, HB, NMAX = e.D, e.L_CUT, e.DAY, e.DT, e.K, e.Q, e.LOG_RANGE, e.W, e.HB, e.NMAX
gdens, gcdf = e.gdens, e.gcdf


@njit(cache=False)
def cause_of(x, lab, par):
    if lab[x] == 1:
        x = par[x]
    return 0 if lab[x] == 0 else 1


@njit(cache=False)
def gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, B0, B1, cpar, gpar, pcount, q, h, lab, par, nfol,
          kids, delta, agg, dl, u, pchild):
    """delta[x]: log-likelihood gain of trade x's evocations if its cause is exogenous instead of endogenous;
    agg[l]: sum of delta over the decision led by primary l. dl[i, j] = log B0[i,j] - log B1[i,j]."""
    N = c.shape[0]; hw = W / HB
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(8192); kind = np.zeros(8192, np.int64); who = np.zeros(8192, np.int64)
    for k in range(N):
        primary_only = nfol[k] > 0
        i = c[k]
        if lab[k] == 1:
            l = par[k]; nfol[l] -= 1; agg[l] -= delta[k]
            agg[k] = delta[k]
        elif lab[k] == 2:
            l = par[k]; kids[l, i] -= 1; delta[l] -= dl[i, c[l]]
            ld = par[l] if lab[l] == 1 else l
            agg[ld] -= dl[i, c[l]]
        dk = agg[k]                      # decision gain if k leads its decision (own delta + followers)
        e0 = np.exp(min(dk, 50.0))
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]] * pcount[0] * e0; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        ek = np.exp(min(delta[k], 50.0))
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 8190:
                break
            l = pl[pp]; j = c[l]
            cl = cause_of(l, lab, par)
            bij = B0[i, j] if cl == 0 else B1[i, j]
            v = bij * gdens(lag[pp], cpar[j], gpar[j]) * pcount[0]
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if (not primary_only) and lag[pp] <= W and lag[pp] > 0.0 and lab[l] != 1 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                v = R[nfol[l]] * q[j, i] * h[b] / hw
                if cl == 0:
                    v *= ek
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v
                if cl == 1:
                    tch += v
                m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                s = r; break
        lab[k] = kind[s]; par[k] = who[s]
        if kind[s] == 1:
            l = who[s]; nfol[l] += 1; agg[l] += delta[k]
        elif kind[s] == 2:
            l = who[s]; kids[l, i] += 1; delta[l] += dl[i, c[l]]
            ld = par[l] if lab[l] == 1 else l
            agg[ld] += dl[i, c[l]]


def fit(data_dir, sweeps=300, seed=0, pooled=False, nolevel=False):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/trades.csv"); rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["instrument"].to_numpy(np.int64)
    N = len(t); T = t1 - t0; nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = e.make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    B0 = np.full((D, D), 0.1); B1 = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.4 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    if nolevel:
        Lq = np.ones(Q)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    kids = np.zeros((N, D), np.int64)
    Lidx = np.zeros((D, nsteps), np.int64); pchild = np.zeros(N)
    burn = sweeps // 2
    acc = dict(B0=np.zeros((D, D)), B1=np.zeros((D, D)), f=np.zeros(D), R=0.0, M=np.zeros((D, D))); nacc = 0
    hw = W / HB
    Gc = np.array([gcdf(cb[x], cpar[c[x]], gpar[c[x]]) for x in range(N)])
    for sw in range(sweeps):
        pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
        dl = np.log(np.maximum(B0, 1e-6)) - np.log(np.maximum(B1, 1e-6))
        comp = ((B0 - B1).T[c] * Gc[:, None]).sum(1)
        if pooled:
            dl[:] = 0.0; comp[:] = 0.0
        delta = (kids * dl.T[c]).sum(1) - comp
        lead = np.where(lab == 1, par, np.arange(N))
        agg = np.bincount(lead, weights=delta, minlength=N)
        jumps, ss2, ndraw = e.ffbs(c, step, lab == 0, binidx, phi, sbin, nsteps, Lq, pri, p,
                                   rng.uniform(size=D), rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, B0, B1, cpar, gpar, pcount, q, h, lab, par, nfol,
              kids, delta, agg, dl, rng.uniform(size=N), pchild)
        if not nolevel:
            sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lq[Lidx[i]] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2; pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            res = minimize(e.kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[c == j]), method="L-BFGS-B",
                           bounds=[(np.log(2), np.log(20)), (np.log(.4), np.log(.9))], options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        Gc = np.array([gcdf(cb[x], cpar[c[x]], gpar[c[x]]) for x in range(N)])
        lead = np.where(lab == 1, par, np.arange(N))
        cause = (lab[lead] == 2).astype(int)
        for kap, Bk in ((0, B0), (1, B1)):
            selp = (cause[pc] == kap) if not pooled else np.ones(len(pc), bool)
            selx = (cause == kap) if not pooled else np.ones(N, bool)
            cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch][selp], c[pc][selp]), 1.0)
            ex = np.bincount(c[selx], weights=Gc[selx], minlength=D)
            Bk[:] = cnt / np.maximum(ex[None, :], 1e-12)
        prim = lab != 1; fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[prim], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        if sw >= burn:
            Mf = np.zeros((D, D)); np.add.at(Mf, (c[fo], c[pf]), 1.0)
            Mf /= np.maximum(np.bincount(c[prim], minlength=D), 1)[None, :]
            acc["B0"] += B0; acc["B1"] += B1; acc["M"] += Mf
            acc["R"] += max(abs(np.linalg.eigvals((np.eye(D) + Mf) @ B1)))
            acc["f"] += np.bincount(c, weights=pchild, minlength=D) / n; nacc += 1
    out = {k: (v / nacc) for k, v in acc.items()}
    res = {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else round(float(v), 4)) for k, v in out.items()}
    res.update(c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), sigma=round(sigma, 3), dwell=round(DT / p, 1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--sweeps", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pooled", action="store_true"); ap.add_argument("--nolevel", action="store_true")
    a = ap.parse_args()
    r = fit(a.data_dir, a.sweeps, a.seed, a.pooled, a.nolevel)
    Path(a.output).write_text(json.dumps(r, indent=1)); print(json.dumps(r))
