import sys, json
import numpy as np
sys.path.insert(0, '.')
import estimate as R
d = sys.argv[1]; sw = int(sys.argv[2]); wu = int(sys.argv[3])
est, diag = R.fit(d, sweeps=sw, warmup=wu, verbose=True)
z = np.load(d + '/labels.npz'); st = R.fit.state
role = z['role']; lab = st['lab']
print("confusion rows=true(base,leg,evoked,news) cols=est")
for r in range(4):
    print(r, np.bincount(lab[role == r], minlength=4))
print("psi", np.round(st['dens'] * 1e3, 3))
print("level pj", st['pj'], "sig", st['sig'])
# news-event size distribution found vs true
ne = np.bincount(st['evid'][lab == 3]); ne = ne[ne > 0]
nt = np.bincount(z['parent'][role == 3]); nt = nt[nt > 0]
print("found events", len(ne), "sizes q", np.percentile(ne, [10, 50, 90, 99]).round(1), "true", len(nt), np.percentile(nt, [10, 50, 90, 99]).round(1))
tr = json.load(open(d + '/truth.json'))
A = np.asarray(tr["branching_matrix"]); Ah = est["A"]
rho = float(np.max(np.abs(np.linalg.eigvals(Ah))))
print("RESULT", json.dumps(dict(name=d, dA=round(float(np.abs(Ah - A).max()), 4), drho=round(rho - tr["spectral_radius"], 4),
      df=(np.asarray(est["f"]) - tr["endogenous_fraction"]).round(4).tolist(),
      dn=(np.asarray(est["n"]) - tr["news_fraction"]).round(4).tolist(), nu=diag["nu_per_day"], alpha=diag["alpha"], load=diag["load"])))
