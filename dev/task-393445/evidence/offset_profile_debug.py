"""Debug: offset log-likelihood profile of single sessions under initial and true parameters."""
import sys, json, numpy as np
sys.path.insert(0, "tasks/task-393445/solution"); sys.path.insert(0, "tasks/task-393445/tests")
import estimate as E, generate_data as G
d, name = sys.argv[1], sys.argv[2]
truth = json.load(open("tasks/task-393445/tests/data/ground_truth.json"))[name]
spec = G.SPECS["hidden/dataset_" + name.split("_")[1]]
stamp, c, sess, opens, closes, win, win_sess = E.load(d)
st = E.Static(opens, closes, win, win_sess)
n = np.bincount(c, minlength=3).astype(float)
phi0 = np.repeat((0.5 * n / st.expo.sum())[:, None], E.K, 1)
for label, A, cp, gp, phi in [("init", np.full((3, 3), 0.1), np.full(3, 8.0), np.full(3, 0.6), phi0),
                              ("true", np.array(truth["branching_matrix"]), np.array(spec["c"], float), np.array(spec["g"], float), phi0)]:
    isb = np.isin(c, E.PUMP); o = np.lexsort((stamp, sess)); o0 = o[~isb[o]]; ob = o[isb[o]]
    ptr0 = np.searchsorted(sess[o0], np.arange(st.S + 1)); ptrb = np.searchsorted(sess[ob], np.arange(st.S + 1))
    grid = np.round(np.arange(-60, 60.01, 0.1), 3)
    tab = E.offset_table(np.tile(grid, (st.S, 1)), stamp[o0], c[o0], ptr0, stamp[ob], c[ob], ptrb, st.opens, st.closes, st.win, st.win_sess,
                         A, cp, gp, phi, np.ones(st.nsteps), st.nst, st.L)
    tru = np.array(truth["pump_clock_offset_s"])
    best = grid[np.argmax(tab, axis=1)]
    print(label, "argmax err", np.round(best - tru, 2).tolist())
    s = 0
    k = np.argmin(abs(grid - tru[s]))
    print(label, "session0 ll at truth", round(tab[s, k], 2), "max", round(tab[s].max(), 2), "at", best[s], "true", tru[s])

# pooled over blocks of 5 sessions (a weekly offset): shift every session of the block together,
# using the true per-session offsets relative to the block (simulates a common weekly offset)
for label, A, cp, gp in [("init", np.full((3, 3), 0.1), np.full(3, 8.0), np.full(3, 0.6)),
                         ("true", np.array(truth["branching_matrix"]), np.array(spec["c"], float), np.array(spec["g"], float))]:
    tru = np.array(truth["pump_clock_offset_s"])
    st2 = stamp.copy(); isb = np.isin(c, E.PUMP)
    # re-stamp: remove each session's true offset, add the offset of the block's first session
    blk = np.array([tru[(s // 5) * 5] for s in range(st.S)])
    st2[isb] = stamp[isb] - tru[sess[isb]] + blk[sess[isb]]
    o = np.lexsort((st2, sess)); o0 = o[~isb[o]]; ob = o[isb[o]]
    ptr0 = np.searchsorted(sess[o0], np.arange(st.S + 1)); ptrb = np.searchsorted(sess[ob], np.arange(st.S + 1))
    grid = np.round(np.arange(-60, 60.01, 0.1), 3)
    tab = E.offset_table(np.tile(grid, (st.S, 1)), st2[o0], c[o0], ptr0, st2[ob], c[ob], ptrb, st.opens, st.closes, st.win, st.win_sess,
                         A, cp, gp, phi0, np.ones(st.nsteps), st.nst, st.L)
    tab = np.where(np.isfinite(tab), tab, -1e300)
    wk = tab.reshape(4, 5, -1).sum(axis=1)
    print(label, "weekly argmax err", np.round(grid[np.argmax(wk, axis=1)] - blk[::5], 2).tolist(),
          "ll gap to 2nd mode >3 s away:", [round(float(w.max() - w[np.abs(grid - grid[np.argmax(w)]) > 3].max()), 1) for w in wk])
