import sys, numpy as np, estimate as R
d = R.load_data(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
m = R.Model(d, kappa=True)
rng = np.random.default_rng(1)
p = np.concatenate([rng.normal(0, 1, R.SIEVE_K), rng.normal(0, 0.3, m.nb), rng.normal(0, 0.3, m.npos)])
f0, g, _ = m.sieve_obj(p)
num = np.zeros_like(p)
for i in range(len(p)):
    e = np.zeros_like(p); e[i] = 1e-6
    num[i] = (m.sieve_obj(p + e)[0] - m.sieve_obj(p - e)[0]) / 2e-6
print("max abs grad err", np.max(np.abs(num - g)), "max |g|", np.max(np.abs(g)))
