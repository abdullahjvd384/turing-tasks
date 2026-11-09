import sys, time, numpy as np
sys.path.insert(0, '.')
import gen, moments as M
spec = dict(gen.BENCH['p1']); spec['outage_frac'] = 0.0
S = int(sys.argv[1]) if len(sys.argv) > 1 else 60
t0 = time.time(); sim = gen.simulate(spec, n_sess=S, seed=7); print('sim', round(time.time()-t0, 1), 's, events', sim['counts'].sum())
A = np.array(spec['A']); c = np.array(spec['c'], float); g = np.array(spec['g'])
v = np.exp(spec['lev_sd']**2) - 1; tau = spec['dwell']
P = M.Problem(sim['counts'], sim['mask'])
x = M.pack(A, c, g, v, tau)
t0 = time.time(); m = P.model(x); print('model', round(time.time()-t0, 2), 's')
A_, W, Wbar, B, mean, v_, tau_ = m
print("kernel mass", [round(M.cell_kernel(c[j], g[j]).sum(), 6) for j in range(3)])
y = sim['counts'].astype(float)
# compare: variance per type in the mid-day block, lag-1 and lag-5 cross-covariances, pooled over bars 120..270
b0 = 135
C = M.block_cov(W, Wbar, B, mean, v, tau, b0).reshape(M.BLK, 3, M.BLK, 3)
yb = y[:, b0:b0 + M.BLK, :]; yb = yb - yb.mean(0)
emp = np.einsum('sbi,sck->bick', yb, yb) / (S - 1)
for lag in (0, 1, 2, 5, 15):
    mod = np.mean([C[b, :, b + lag, :] for b in range(M.BLK - lag)], 0)
    em = np.mean([emp[b, :, b + lag, :] for b in range(M.BLK - lag)], 0)
    print('lag', lag, '\n model', np.round(mod, 3).tolist(), '\n empir', np.round(em, 3).tolist())
print('mean model', np.round(mean[b0:b0+3], 3).tolist(), 'emp', np.round(y[:, b0:b0+3].mean(0), 3).tolist())
sim20 = gen.simulate(gen.BENCH['p1'], n_sess=20, seed=11)
P20 = M.Problem(sim20['counts'], sim20['mask'])
t0 = time.time(); val = P20.nll(x); print('nll eval (20 sessions, with outages)', round(time.time() - t0, 2), 's', round(val, 2))
