"""Errors of v2/fits/<method>/*.json against v2 truth (hiddenview / cal / ../edge)."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evalfits import errors
V = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") if not os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fits")) else os.path.dirname(os.path.abspath(__file__))
def truth(n):
    if n.startswith("edge_"): return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "edge", n, "truth.json")
    if "_o" in n: return os.path.join(V, "cal", n, "truth.json")
    return os.path.join(V, "hiddenview", n, "truth.json")
for m in sys.argv[1:] or sorted(os.listdir(os.path.join(V, "fits"))):
    W = [0, 0, 0, 0]
    for f in sorted(glob.glob(os.path.join(V, "fits", m, "*.json"))):
        n = os.path.basename(f)[:-5]
        if n.startswith("dev_"): continue
        a = json.load(open(f)); e = errors(a, json.load(open(truth(n))))
        W = [max(W[0], e['A']), max(W[1], abs(e['rho'])), max(W[2], e['f']), max(W[3], e['q'])]
        print(f"{m:15s} {n:12s} A {e['A']:.3f} rho {e['rho']:+.3f} f {e['f']:.3f} q {e['q']:.3f} ({a.get('secs',0):.0f}s)")
    print(f"{m:15s} WORST        A {W[0]:.3f} rho {W[1]:.3f} f {W[2]:.3f} q {W[3]:.3f}")
