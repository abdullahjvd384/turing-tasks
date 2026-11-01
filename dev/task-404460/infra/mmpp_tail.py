

def counted_next_generation(c, lab, par, nfol, cb, cpar, gpar):
    """6 x 6 next-generation matrix counted from one sampled labelling (index status * 3 + instrument)."""
    D = R.D
    N = c.shape[0]
    status = np.where(lab == 1, 1, (nfol > 0).astype(np.int64))      # burst status of each trade's decision
    prim = np.where(lab == 1, par, np.arange(N))                        # primary trade of each trade's decision
    endo = lab[prim] == 2
    x = np.flatnonzero(endo)
    p = par[prim[x]]                                                    # parent trade of the decision
    cnt = np.zeros((2 * D, 2 * D))
    np.add.at(cnt, (status[x] * D + c[x], status[p] * D + c[p]), 1.0)
    expo = np.zeros(2 * D)
    mass = np.array([R.gcdf(cb[l], cpar[c[l]], gpar[c[l]]) for l in range(N)])
    np.add.at(expo, status * D + c, mass)
    return cnt / np.maximum(expo[None, :], 1e-12)


def fit(data_dir, sweeps=800, seed=1):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/trades.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    D, DT, K, W, HB, NMAX = R.D, R.DT, R.K, R.W, R.HB, R.NMAX
    N = len(t); T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = R.make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    B = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    piv = np.array([0.2, 0.2, 0.2]); r = np.r_[0.0, np.full(NMAX, 1.0 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.4 * n / T)[:, None], K, 1)
    Lk = [np.exp(np.linspace(-1.5, 1.5, KS)) for _ in range(D)]
    Pm = [np.full((KS, KS), 0.02 / (KS - 1)) + np.eye(KS) * (0.98 - 0.02 / (KS - 1)) for _ in range(D)]
    pi0 = [np.full(KS, 1.0 / KS) for _ in range(D)]
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    cH = np.zeros(N, np.int64); cS = np.zeros(N, np.int64)
    Lflat = np.ones(D * nsteps); Lidx = (np.arange(D)[:, None] * nsteps + np.arange(nsteps)[None, :]).astype(np.int64)
    pchild = np.zeros(N)
    burn = sweeps // 2
    accB = np.zeros((D, D)); accK = np.zeros((2 * D, 2 * D)); accF = np.zeros(D); nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        bg = lab == 0
        for i in range(D):
            cnt = np.bincount(step[bg & (c == i)], minlength=nsteps).astype(float)
            expo = phi[i, sbin] * DT
            EL, Lk[i], Pm[i], pi0[i], _ = baum_welch(cnt, expo, Lk[i], Pm[i], pi0[i], rng.uniform(size=nsteps))
            Lflat[i * nsteps:(i + 1) * nsteps] = EL
        R.gibbs(c, step, binidx, kptr, pl, lag, Lflat, Lidx, phi, B, cpar, gpar, piv, r, q, h, lab, par, nfol,
                cH, cS, rng.uniform(size=N), pchild)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lflat[i * nsteps:(i + 1) * nsteps] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            res = minimize(R.kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[c == j]), method="L-BFGS-B",
                           bounds=[(np.log(R.C_LO), np.log(R.C_HI)), (np.log(R.G_LO), np.log(R.G_HI))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        M = R.masses(c, cb, cpar, gpar)
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        B = cnt / np.maximum(M[None, :], 1e-12)
        prim = np.flatnonzero(lab != 1)
        status = nfol[prim] > 0
        a = np.zeros(len(prim), np.int64)
        ev_ = lab[prim] == 2
        pp = par[prim[ev_]]
        a[ev_] = 1 + ((lab[pp] == 1) | (nfol[pp] > 0)).astype(np.int64)
        for g in range(3):
            sel = a == g
            piv[g] = (status[sel].sum() + 0.5) / (sel.sum() + 1.0)
        piv = np.clip(piv, 1e-4, 1 - 1e-4)
        hist = np.bincount(nfol[prim[status]], minlength=NMAX + 1)[:NMAX + 1].astype(float)
        hist[1:] += 0.5; hist[0] = 0.0
        r = hist / hist.sum()
        fo = lab == 1; pf = par[fo]
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        if sw >= burn:
            accB += B; accK += counted_next_generation(c, lab, par, nfol, cb, cpar, gpar)
            accF += np.bincount(c, weights=pchild, minlength=D) / n; nacc += 1
    Bm = accB / nacc; f = np.clip(accF / nacc, 0.0, 1.0)
    Bm = np.where(Bm < 1e-4, 0.0, Bm)
    Rm = float(np.max(np.abs(np.linalg.eigvals(accK / nacc))))
    return {"decision_matrix": [[float(x) for x in row] for row in Bm.round(6)],
            "reflexivity_index": round(Rm, 6),
            "endogenous_fraction": [float(x) for x in f.round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(fit(a.data_dir), fh, indent=1)
