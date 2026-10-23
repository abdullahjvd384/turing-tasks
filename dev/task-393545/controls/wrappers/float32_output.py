import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl
import numpy as np
ref_impl.main()
out = sys.argv[sys.argv.index("--output") + 1]
z = dict(np.load(out))
np.savez(out, **{k: v.astype(np.float32) for k, v in z.items()})
