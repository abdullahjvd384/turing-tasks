import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proto"))
import numpy as np, gen2, gen
k, out, off = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
r = gen.run_one(k, out, off, save_latent=True)
print(k, off, r['n_trades'], r['n_by_instrument'], 'rho', round(r['spectral_radius'], 3), 'f', np.round(r['endogenous_fraction'], 3),
      'q', np.round(r['abandoned_share'], 3), 'legs', np.round(r['leg_share'], 3), flush=True)
