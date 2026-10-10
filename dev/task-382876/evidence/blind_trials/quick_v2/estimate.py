"""Joint nonparametric EM (EMS) for epidemic curve g and incubation pmf f on a
fine grid, with doubly interval-censored data and right truncation at T."""
import argparse, json
import numpy as np
import pandas as pd

H = 0.25
UMAX = 21.0


def smooth(x, k):
    if k <= 0:
        return x
    w = np.array([1.0, 2.0, 1.0]) / 4.0
    for _ in range(k):
        p = np.concatenate([x[:1], x, x[-1:]])
        x = np.convolve(p, w, mode="valid")
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    df = pd.read_csv(f"{a.data_dir}/cases.csv")
    T = int(json.load(open(f"{a.data_dir}/study.json"))["study_end_day"])
    m = int(round(1 / H))
    nt = (T + 1) * m
    nu = int(UMAX / H) + 1
    ti = (np.arange(nt) + 0.5) * H  # infection grid (midpoints)
    # u_j = (j)*H ; t_i + u_j in [o, o+1)
    ci, cj, cc = [], [], []
    for k, (s, e, o) in enumerate(df[["exposure_start", "exposure_end", "onset"]].to_numpy()):
        ii = np.arange(s * m, (e + 1) * m)
        for i in ii:
            jlo = int(np.ceil((o - ti[i]) / H - 1e-9))
            jhi = int(np.floor((o + 1 - ti[i]) / H - 1e-9))
            jlo = max(jlo, 0); jhi = min(jhi, nu - 1)
            if jhi < jlo:
                continue
            js = np.arange(jlo, jhi + 1)
            ci.append(np.full(js.size, i)); cj.append(js); cc.append(np.full(js.size, k))
    ci = np.concatenate(ci); cj = np.concatenate(cj); cc = np.concatenate(cc)
    n = len(df)
    # truncation cells: t_i + u_j >= T+1 (unobservable)
    I, J = np.meshgrid(np.arange(nt), np.arange(nu), indexing="ij")
    obs = (ti[I] + J * H) < T + 1
    g = np.ones(nt) / nt
    f = np.ones(nu) / nu
    for it in range(1500):
        w = g[ci] * f[cj]
        tot = np.bincount(cc, w, minlength=n)
        r = w / tot[cc]
        G = np.bincount(ci, r, minlength=nt)
        Fm = np.bincount(cj, r, minlength=nu)
        joint = np.outer(g, f)
        P = joint[obs].sum()
        ghost = joint * (~obs) * (n * (1 - P) / P) / max(1 - P, 1e-300) if P < 1 else 0 * joint
        G = G + ghost.sum(1); Fm = Fm + ghost.sum(0)
        gn = smooth(G, 2); gn /= gn.sum()
        fn = smooth(Fm, 1); fn /= fn.sum()
        d = np.abs(fn - f).max()
        g, f = gn, fn
        if d < 1e-8 and it > 50:
            break
    # quantiles: pmf at points u_j = j*H, treat mass spread over [u_j - H/2, u_j + H/2]
    edges = np.concatenate([[0.0], (np.arange(nu) + 0.5) * H])
    mass = f.copy()
    cdf = np.concatenate([[0.0], np.cumsum(mass)])
    q = lambda p: float(np.interp(p, cdf, edges))
    json.dump({"median": q(0.5), "q95": q(0.95)}, open(a.output, "w"))


if __name__ == "__main__":
    main()
