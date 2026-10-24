import sys, math, numpy as np
import fam2, graph as Gr
sys.path.insert(0, "../proto"); import naive
p = fam2.A
G0, G1, G2, logD = fam2.build(p)
x = np.linspace(-4, 24, 2801)
for nm, G in (("G1", G1), ("G2", G2)):
    print(nm, "max|G''|", round(np.abs(np.gradient(np.gradient(G(x), x), x)).max(), 2))
fs = np.round(np.arange(12.0, 15.81, 0.3), 2)
T = []
for f in fs:
    t2 = Gr.times(G0, G1, G2, logD, f, p["a"], p["b"], p["xl"], p["xr"])
    T.append(t2)
T = np.array(T)
for f, t in zip(fs, T):
    print(f"f={f:5.2f}  T_ab={t[0]:10.2f} ms ({t[0]/p['dt']:8.0f} dt)  T_ba={t[1]:10.2f} ms ({t[1]/p['dt']:8.0f} dt)")
print("2nd diff ln T_ab:", np.round(np.diff(np.log(T[:, 0]), 2), 3))
print("2nd diff ln T_ba:", np.round(np.diff(np.log(T[:, 1]), 2), 3))
meas = [i for i, f in enumerate(fs) if 13.35 <= f <= 14.65]
for tgt_i in [i for i, f in enumerate(fs) if f < 13.3 or f > 14.7]:
    for nm, fn in [("bell", naive.bell_extrap), ("quad", lambda F, k, t: math.exp(np.polyval(np.polyfit(F, np.log(k), 2), t)))]:
        e = [1 / fn(fs[meas], 1 / T[meas, j], fs[tgt_i]) for j in range(2)]
        print(f"  target {fs[tgt_i]:5.2f} {nm}: err ln {math.log(e[0]/T[tgt_i,0]):+.2f} {math.log(e[1]/T[tgt_i,1]):+.2f}")
