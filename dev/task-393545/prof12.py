import importlib.util, time, numpy as np
spec = importlib.util.spec_from_file_location("E", "../../tasks/task-393545/solution/estimate.py"); E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
P = E.prep("stage/k0/hidden_1")
t, c, kptr, pl, lag, wend, ca, cb, cn = (P[k] for k in ("t", "c", "kptr", "pl", "lag", "wend", "ca", "cb", "cn"))
A = np.full((3, 3), 0.3); cp = np.full(3, 3.0); gp = np.full(3, 3.0); effl = np.ones(len(t)); bk = np.full(len(t), 1e-3)
E.kernel_obs_obj(3.0, 3.0, 0, c, kptr, pl, lag, A, cp, gp, effl, bk, ca, cb, cn); E.refr_loss_j(3.0, 3.0, 0, t, c, kptr, pl, lag, wend, A, effl); E.refr_loss(t, c, kptr, pl, lag, wend, cp, gp)
for name, f in (("kernel_obs_obj", lambda: E.kernel_obs_obj(3.0, 3.0, 0, c, kptr, pl, lag, A, cp, gp, effl, bk, ca, cb, cn)),
                ("refr_loss_j", lambda: E.refr_loss_j(3.0, 3.0, 0, t, c, kptr, pl, lag, wend, A, effl)),
                ("refr_loss", lambda: E.refr_loss(t, c, kptr, pl, lag, wend, cp, gp))):
    t0 = time.time(); [f() for _ in range(5)]; print(name, round((time.time() - t0) / 5 * 1000, 1), "ms per call")
print("pairs", len(pl), "spikes", len(t))
