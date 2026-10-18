# ============================================================================ structure search
def log(msg, verbose):
    if verbose:
        print("[%6.1f s] %s" % (time.time() - T0, msg), file=sys.stderr, flush=True)


def bic(ll, k, n):
    return -2 * ll + k * np.log(n)


class _Stop(Exception):
    pass


def fit_stable(m, th0, maxiter, xi_tol=5e-5, patience=4):
    """L-BFGS-B with the exact gradient, stopped early once xi has been stable for `patience`
    iterations (the remaining parameters move along directions that do not change xi)."""
    lo, hi = [1e-3, -10.0], [0.9, 10.0]
    for comp in m.comps:
        l, h = comp.bounds()
        lo += l
        hi += h
    th0 = np.clip(th0, lo, hi)
    hist = []

    def cb(xk):
        hist.append(float(xk[0]))
        if len(hist) > patience and max(abs(hist[-1] - v) for v in hist[-patience - 1:-1]) < xi_tol:
            raise _Stop()
    last = {"x": th0, "f": None}

    def fun(th):
        f, g = m.nll(th)
        last["x"], last["f"] = th.copy(), f
        return f, g
    try:
        r = minimize(fun, th0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), callback=cb,
                     options={"maxiter": maxiter, "maxfun": int(1.5 * maxiter) + 10, "ftol": 1e-12,
                              "gtol": 1e-3, "maxcor": 25})
        return r.x, -r.fun
    except _Stop:
        return last["x"], -last["f"]


def _fit_candidate(args):
    """worker: (x, comps, th0, maxiter) -> (th, ll)"""
    x, comps, th0, maxiter = args
    m = Model(x, comps)
    return fit_stable(m, th0, maxiter)


def _fit_many(x, cands, maxiter, workers):
    """fit several (comps, th0) candidates, in parallel processes when workers > 1 (fork only)"""
    jobs = [(x, comps, th0, maxiter) for comps, th0 in cands]
    if workers > 1 and hasattr(os, "fork") and len(jobs) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(min(workers, len(jobs))) as pool:
            return pool.map(_fit_candidate, jobs)
    return [_fit_candidate(j) for j in jobs]


def estimate(x, verbose=False, workers=None):
    n = x.size
    if workers is None:
        workers = max(1, min(2, os.cpu_count() or 1))
    # stage 0: plain GPD
    m0 = Model(x, [])
    th, ll = fit_stable(m0, np.array([0.15, np.log(np.mean(x))]), 100)
    log("gpd: xi %.4f ll %.2f" % (th[0], ll), verbose)
    # stage 1: one fast factor
    fast = Fast()
    m1 = Model(x, [fast])
    th0 = np.concatenate([th, fast.init(6.0)])
    th0[1] -= 0.45 * 1.5
    th, ll = fit_stable(m1, th0, 120)
    cur = dict(th=th, ll=ll, comps=[fast], bic=bic(ll, m1.npar(), n))
    log("fast: xi %.4f ll %.2f %s" % (th[0], ll, m1.describe(th)), verbose)
    # stage 2: slow binary factors while BIC improves (at most 3)
    for stage in range(3):
        if time.time() - T0 > 0.4 * TIME_BUDGET:
            log("time budget: no more slow factors", verbose)
            break
        comps = cur["comps"] + [Binary()]
        th0 = np.concatenate([cur["th"], comps[-1].init(500.0 if stage == 0 else 3000.0)])
        th0[1] -= 0.25
        m = Model(x, comps)
        thc, llc = fit_stable(m, th0, 120)
        b = bic(llc, m.npar(), n)
        log("slow +%d: xi %.4f ll %.2f bic %.1f (cur %.1f) %s" % (stage + 1, thc[0], llc, b, cur["bic"], m.describe(thc)), verbose)
        if b < cur["bic"]:
            cur = dict(th=thc, ll=llc, comps=comps, bic=b)
        else:
            break
    # stage 3: storm-type coupling of the fast factor (two initialisations, in parallel if possible)
    fast_th = cur["th"][2:2 + fast.size]
    ftp, fvp = fast.split(fast_th)
    dwell = fast.m - 1 + 1 / _sig(ftp[0])
    cands = []
    for lev, (fa, fb) in (((0.35, -0.35), (max(dwell / 1.6, 1.6), dwell * 4)),
                          ((0.5, -0.3), (max(dwell / 2, 1.6), dwell * 2.5))):
        cf = CoupledFast()
        th_c = cf.init(150.0, (fa, fb), [lev[1] - lev[0]], fvp, fast_eta=[ftp[1:], ftp[1:]])
        th0 = np.concatenate([cur["th"][:2], th_c, cur["th"][2 + fast.size:]])
        th0[1] += lev[0]
        cands.append(([cf] + cur["comps"][1:], th0))
    res = _fit_many(x, cands, 60, workers)
    k = int(np.argmax([r[1] for r in res]))
    comps, thc = cands[k][0], res[k][0]
    m = Model(x, comps)
    thc, llc = fit_stable(m, thc, 150)
    b = bic(llc, m.npar(), n)
    log("coupled: xi %.4f ll %.2f bic %.1f (cur %.1f) %s" % (thc[0], llc, b, cur["bic"], m.describe(thc)), verbose)
    if b < cur["bic"]:
        cur = dict(th=thc, ll=llc, comps=comps, bic=b)
    log("final: xi %.4f %s" % (cur["th"][0], Model(x, cur["comps"]).describe(cur["th"])), verbose)
    return float(cur["th"][0]), cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    x = np.loadtxt(os.path.join(args.data_dir, "depths.csv"), delimiter=",", skiprows=1, usecols=1)
    xi, _ = estimate(x, verbose=args.verbose, workers=args.workers)
    with open(args.output, "w") as fh:
        json.dump({"xi": xi}, fh)


if __name__ == "__main__":
    main()
