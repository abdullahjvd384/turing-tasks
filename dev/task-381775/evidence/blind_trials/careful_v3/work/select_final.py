

# ----------------------------------------------------------------------------------------------
# Selection of the publication-function structure
# ----------------------------------------------------------------------------------------------

def expected_fine(m, r, edges):
    """expected number of published studies per fine t-bin under fitted model r"""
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
    """CUSUM of observed-minus-expected counts within each plateau: where is a transition missing?"""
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
    return newlev, comps, pos


def alt_kinds(cp):
    k, c, w = cp["kind"], cp["c"], cp["w"]
    # rough width equivalences: probit w ~ 1.7 * logistic scale ~ lin half-width / 1.7
    if k == "step":
        ws = dict(ramp=0.3, logi=0.18, lin=0.5)
    elif k == "ramp":
        ws = dict(ramp=w, logi=w / 1.7, lin=1.7 * w)
    elif k == "logi":
        ws = dict(ramp=1.7 * w, logi=w, lin=2.9 * w)
    else:
        ws = dict(ramp=w / 1.7, logi=w / 2.9, lin=w)
    out = []
    for kind in ("step", "ramp", "logi", "lin"):
        if kind == k:
            continue
        out.append(dict(kind=kind, c=c, w=0.0 if kind == "step" else float(max(ws[kind], 0.12))))
    return out


def swap_pass(m, r, log, deadline, only=None, screen_iter=150):
    """try replacing transitions by the other kinds; keep any likelihood improvement.
    Each alternative is first fitted cheaply; it is refitted to full precision only when its
    penalised score is close to the current model's.  Returns the final model and the variants
    evaluated around it (complete only when the last sweep covered every transition)."""
    pen = 0.5 * np.log(m.n)
    improved = True
    evals = []
    complete = False
    while improved and time.time() < deadline:
        improved = False
        evals = []
        cur_score = r["ll"] - pen * n_shape_params(r)
        ks = range(len(r["comps"])) if only is None else [k for k in only if k < len(r["comps"])]
        for k in ks:
            for alt in alt_kinds(r["comps"][k]):
                if time.time() > deadline:
                    break
                comps = [dict(cp) for cp in r["comps"]]
                comps[k] = alt
                r2 = m.fit(r["levels"], comps, g=r["g"], maxiter=screen_iter, ftol=1e-9)
                sc2 = r2["ll"] - pen * n_shape_params(r2)
                if r2["ll"] > r["ll"] - 3.0 or sc2 > cur_score - 4.0:
                    r2 = m.refit(r2)
                log(f"   swap {k}->{alt['kind']}: ll={r2['ll']:.2f} (cur {r['ll']:.2f}) mean={r2['mean']:.4f}")
                evals.append(r2)
                if r2["ll"] > r["ll"] + 0.5:
                    r = r2
                    improved = True
                    break
            if improved:
                break
        else:
            complete = time.time() < deadline
    return r, (evals if complete else [])


def n_shape_params(r):
    return sum(2 for cp in r["comps"] if cp["kind"] != "step")


def c_index(m, comps, k):
    """position of transition k's location parameter in the parameter vector"""
    j = m.nG + len(comps) + 1
    for i in range(k):
        if comps[i]["kind"] != "step":
            j += 2
    return j


def fit_fixed_c(m, x0, comps, k, c):
    """refit with transition k's location held at c (all other parameters free)"""
    comps = [dict(cp) for cp in comps]
    comps[k]["c"] = float(c)
    bd = m.bounds(comps)
    j = c_index(m, comps, k)
    bd[j] = (float(c), float(c))
    lo = np.array([l if l is not None else -np.inf for l, h in bd])
    hi = np.array([h if h is not None else np.inf for l, h in bd])
    x = np.clip(np.array(x0, float), lo, hi)
    res = minimize(lambda z: m.fobj(z, comps), x, jac=True, method="L-BFGS-B", bounds=bd,
                   options=dict(maxiter=2000, ftol=m.ftol, gtol=1e-7))
    return m.result(res.x, comps)


def profile_mean(m, r, k, deadline, step=0.08, maxsteps=7, cut=5.0):
    """Average of the G-mean along the profile likelihood of a smooth transition's location,
    weighted by exp(profile log-likelihood) (flat prior on the location).  The likelihood is
    nearly flat along this direction for smooth publication functions, so the weighted average
    is a steadier estimate than the single maximiser."""
    c0 = r["comps"][k]["c"]
    lls = [r["ll"]]; means = [r["mean"]]
    for sgn in (-1, 1):
        x = r["x"]
        for i in range(1, maxsteps + 1):
            if time.time() > deadline:
                break
            q = fit_fixed_c(m, x, r["comps"], k, c0 + sgn * i * step)
            lls.append(q["ll"]); means.append(q["mean"])
            x = q["x"]
            if q["ll"] < r["ll"] - cut:
                break
    lls = np.array(lls); wts = np.exp(lls - max(lls.max(), r["ll"]))
    return float(wts @ np.array(means) / wts.sum())


def fit_floor(m, r):
    """refit model r with its lowest plateau held at exactly one tenth of the highest"""
    comps = r["comps"]
    x = m.pack(r["g"], r["levels"], comps)
    bd = m.bounds(comps)
    j = m.nG + int(np.argmin(r["levels"]))
    bd[j] = (-LOG10, -LOG10)
    x[j] = -LOG10
    lo = np.array([l if l is not None else -np.inf for l, h in bd])
    hi = np.array([h if h is not None else np.inf for l, h in bd])
    res = minimize(lambda z: m.fobj(z, comps), np.clip(x, lo, hi), jac=True, method="L-BFGS-B", bounds=bd,
                   options=dict(maxiter=3000, ftol=m.ftol, gtol=1e-7))
    return m.result(res.x, comps)


FLOOR_PRIOR = 5.0    # prior odds (incl. Occam factor) for "lowest level is exactly the stated floor"


def averaged_mean(r, variants, m, log, deadline):
    """Posterior-style average over the final model, its single-transition kind swaps (BIC
    weights) and, for each, the sub-model whose lowest plateau sits exactly at the stated floor
    p_max/10 (prior odds FLOOR_PRIOR).  The mean of a free-floor model with smooth transitions is
    replaced by its profile-likelihood average along the transition location."""
    n = m.n
    models = [r] + list(variants)
    sc = np.array([q["ll"] - 0.5 * np.log(n) * n_shape_params(q) for q in models])
    wts = np.exp(sc - sc.max()); wts /= wts.sum()
    scores, means = [], []
    for q, wq in zip(models, wts):
        pen = 0.5 * np.log(n) * n_shape_params(q)
        if wq <= 0.02 or time.time() > deadline:
            scores.append(q["ll"] - pen); means.append(q["mean"])
            continue
        mq = q["mean"]
        shift = 0.0
        for k, cp in enumerate(q["comps"]):
            if cp["kind"] != "step" and time.time() < deadline:
                shift += profile_mean(m, q, k, deadline) - q["mean"]
        mq += shift
        scores.append(q["ll"] - pen); means.append(mq)
        log(f"   variant ll={q['ll']:.2f} mean={q['mean']:.4f} profile-avg={mq:.4f} {fmt(q)} lev={np.round(q['levels'], 3)}")
        if time.time() < deadline:
            qb = fit_floor(m, q)
            scores.append(qb["ll"] - pen + np.log(FLOOR_PRIOR)); means.append(qb["mean"])
            log(f"   floor   ll={qb['ll']:.2f} mean={qb['mean']:.4f} (dLL {q['ll'] - qb['ll']:.2f})")
    scores = np.array(scores)
    w = np.exp(scores - scores.max()); w /= w.sum()
    return float(w @ np.array(means))


def select(y, s, thresh=20.0, maxc=5, width=0.05, ntop=2, screen_iter=150, nrefine=2,
           budget=300.0, hard=400.0, verbose=False, t_start=None, state=None):
    t0 = time.time() if t_start is None else t_start
    deadline = t0 + budget      # no new round starts after this
    hard_deadline = t0 + hard   # no new screening / swap fit starts after this

    def log(msg):
        if verbose:
            print(f"[{time.time() - t0:6.1f}s] {msg}", file=sys.stderr, flush=True)

    m = Model(y, s)
    lo, hi = m.tq
    edges = np.arange(np.floor(lo / width) * width, np.ceil(hi / width) * width + width / 2, width)
    O = np.bincount(np.searchsorted(edges, m.t, side="right"), minlength=len(edges) + 1).astype(float)
    if state is None:
        state = {}
    r = m.fit(np.array([1.0]), [])
    state["est"] = r["mean"]
    path = [dict(nc=0, ll=r["ll"], mean=r["mean"], lr=None, comps=[])]
    log(f"nc=0 ll={r['ll']:.2f} mean={r['mean']:.4f}")
    for nc in range(1, maxc + 1):
        if time.time() > deadline:
            log("time budget reached; stopping")
            break
        props = proposals(m, r, edges, O, ntop=ntop)
        cands = []
        for stat, x, ratio in props:
            rc = float(np.clip(ratio, 0.2, 5.0))
            for kind, w0, ra in [("step", 0.0, rc), ("ramp", 0.4, rc), ("lin", 0.6, rc)]:
                if time.time() > hard_deadline:
                    break
                lev, comps, pos = insert(r, x, kind, w0, ra)
                r2 = m.fit(lev, comps, g=r["g"], maxiter=screen_iter, ftol=1e-9)
                r2["newk"] = pos
                cands.append(r2)
                log(f"   screen {kind} x={x:.2f} w0={w0} stat={stat:.1f} ll={r2['ll']:.2f} LR~{2*(r2['ll']-r['ll']):.1f}")
        if not cands:
            break
        cands.sort(key=lambda q: -q["ll"])
        best = None
        for q in cands[:nrefine]:
            q2 = m.refit(q)
            q2["newk"] = q["newk"]
            log(f"   refit ll={q2['ll']:.2f} LR={2*(q2['ll']-r['ll']):.1f} mean={q2['mean']:.4f} {fmt(q2)}")
            if best is None or q2["ll"] > best["ll"]:
                best = q2
        lr = 2 * (best["ll"] - r["ll"])
        if lr < thresh:
            log(f"best addition LR={lr:.1f} < {thresh}: stop")
            break
        best, _ = swap_pass(m, best, log, hard_deadline, only=[best["newk"]])
        lr = 2 * (best["ll"] - r["ll"])
        r = best
        state["est"] = r["mean"]
        path.append(dict(nc=nc, ll=r["ll"], mean=r["mean"], lr=lr, comps=r["comps"], levels=list(r["levels"])))
        log(f"nc={nc} ll={r['ll']:.2f} LR={lr:.1f} mean={r['mean']:.4f} lev={np.round(r['levels'], 3)} {fmt(r)}")
    r["final_mean"] = r["mean"]
    if len(r["comps"]) >= 1 and time.time() < t0 + 360.0:
        r2, variants = swap_pass(m, r, log, hard_deadline)
        if r2 is not r:
            log(f"final swaps: ll={r2['ll']:.2f} mean={r2['mean']:.4f} {fmt(r2)}")
            path.append(dict(nc=len(r2["comps"]), ll=r2["ll"], mean=r2["mean"], lr=0.0, comps=r2["comps"],
                             levels=list(r2["levels"])))
        r = r2
        state["est"] = r["mean"]
        r["final_mean"] = averaged_mean(r, variants if variants else [], m, log, hard_deadline)
    log(f"final: mean(best)={r['mean']:.4f} averaged={r['final_mean']:.4f}")
    return r, path


def fmt(r):
    return " ".join(f"{cp['kind']}@{cp['c']:.2f}/{cp['w']:.2f}" for cp in r["comps"])


# ----------------------------------------------------------------------------------------------

def read_studies(path):
    import pandas as pd
    d = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in d.columns}
    y = pd.to_numeric(d[cols["estimate"]], errors="coerce").to_numpy(float)
    s = pd.to_numeric(d[cols["std_error"]], errors="coerce").to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    return y[ok], s[ok]


def main():
    import argparse, json, os
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    y, s = read_studies(os.path.join(args.data_dir, "studies.csv"))
    est = None
    state = {}
    try:
        r, path = select(y, s, verbose=args.verbose, t_start=t_start, state=state)
        est = float(r["final_mean"])
    except Exception as e:  # never leave without an answer: use the last accepted model
        print(f"selection failed: {e!r}", file=sys.stderr)
        est = state.get("est")
    if est is None or not np.isfinite(est):
        # fall back: inverse-variance weighted mean of the published estimates
        wt = 1.0 / s ** 2
        est = float(np.sum(wt * y) / np.sum(wt))
    with open(args.output, "w") as f:
        json.dump({"mean_effect": est}, f)
    if args.verbose:
        print(f"mean_effect={est:.5f} time={time.time() - t_start:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
