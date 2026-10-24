import sys, math
import numpy as np
from model import *
F_REF = 14.0
ctrl_x = np.array([-4, -2, 0, 2, 4.5, 6.5, 8, 9.5, 11, 13, 15, 17, 19, 21, 23.0])
ctrl_u = np.array([9, 2.6, 0, 1.6, 3.4, 2.4, 1.9, 2.3, 3.2, 1.9, 0.8, 0.4, 1.0, 2.8, 6.0])
G0 = landscape(ctrl_x, ctrl_u, F_REF, -4, 23)
logD = logD_fn(10.0, [(math.log(0.35), 11.0, 2.0)])
x = np.linspace(-6, 26, 3201)
Uref = G0(x) - F_REF * x / KT
d2 = np.gradient(np.gradient(Uref, x), x)
print("max |U''| in [-4,23]:", np.abs(d2[(x > -4) & (x < 23)]).max(), "U'' at 0:", d2[np.argmin(abs(x))])
dt=0.05
for f in [13.4, 13.7, 14.0, 14.3, 14.6, 12.8, 12.5]:
    U = G0(x) - f * x / KT
    p = np.exp(-(U - U.min())); p /= p.sum()
    pF = p[x < 7].sum()
    Tab, Tba = mfpt(G0, logD, f, 0.0, 16.0)
    print(f"f={f:5.2f} pF={pF:.3f}  T(0->16)={Tab:9.2f} ms ({Tab/dt:7.0f} dt)  T(16->0)={Tba:9.2f} ms ({Tba/dt:7.0f} dt)")
