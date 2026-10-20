"""Diagnostic: weekly offset log-likelihood profile (relative to the true offset) at the final parameters
of a fit with offsets fixed at the truth ("true") or fitted ("fit")."""
import sys, json, numpy as np
sys.path.insert(0, "tasks/task-393445/solution")
import estimate as E
d, name, how = sys.argv[1], sys.argv[2], sys.argv[3]
truth = json.load(open("tasks/task-393445/tests/data/ground_truth.json"))[name]
tru = np.array(truth["pump_clock_offset_s"])
S = {}
E.estimate(d, fixed_offsets=tru if how == "true" else None, state=S, n_iter=int(sys.argv[4]) if len(sys.argv) > 4 else E.N_ITER)
st = S["st"]; c = S["c"]; sess = S["sess"]; stamp = S["stamp"]
isb = np.isin(c, E.PUMP); o = np.lexsort((stamp, sess)); o0 = o[~isb[o]]; ob = o[isb[o]]
ptr0 = np.searchsorted(sess[o0], np.arange(st.S + 1)); ptrb = np.searchsorted(sess[ob], np.arange(st.S + 1))
rel = np.round(np.arange(-4, 4.001, 0.1), 3)
tab = E.offset_table(tru[:, None] + rel[None, :], stamp[o0], c[o0], ptr0, stamp[ob], c[ob], ptrb, st.opens, st.closes, st.win, st.win_sess,
                     S["A"], S["cpar"], S["gpar"], S["phi"], S["EL"], st.nst, st.L)
wk = tab.reshape(4, 5, -1).sum(axis=1)
print(how, "full_ll", round(S["full_ll"], 2), "A", np.round(S["A"], 3).tolist(), "c", np.round(S["cpar"], 2), "g", np.round(S["gpar"], 2))
for w in range(4):
    k0 = np.argmin(abs(rel))
    print(f"week {w}: argmax rel {rel[np.argmax(wk[w])]:+.1f}  ll(max)-ll(truth) {wk[w].max() - wk[w][k0]:.1f}  ll at rel -2,-1,0,+1,+2:",
          np.round(wk[w][[k0 - 20, k0 - 10, k0, k0 + 10, k0 + 20]] - wk[w][k0], 1).tolist())
