"""hidden_4 diagnosis: W chain size and the stated stay restriction. usage: diag4.py <mode> where mode is J3, J4 or c6."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution")]
import numpy as np
import generate_data as G
import estimate as O

mode = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else "hidden_4"
p = G.SPECS[name]; tr = G.truth(p)
R, V, X, S = G.simulate(p)
STAY = 0.92


def project(PW):
    """Each row: diagonal at least STAY, off-diagonal mass rescaled (the constrained multinomial maximum)."""
    P = PW.copy()
    for j in range(len(P)):
        if P[j, j] < STAY:
            off = P[j].copy(); off[j] = 0
            P[j] = off / off.sum() * (1 - STAY) if off.sum() > 0 else np.full(len(P), (1 - STAY) / (len(P) - 1))
            P[j, j] = STAY
    return P


class C6(O.Model):
    def em_step(self, p):
        ll, q = super().em_step(p)
        q[3] = project(q[3])
        return ll, q

    def unpack(self, th):
        q = super().unpack(th)
        q[3] = project(q[3])
        return q


t0 = time.time()
if mode in ("J3", "J4"):
    s = O.fit_best(R, V, X, J=int(mode[1]))
else:
    m = C6(R, V, X)
    p0 = m.start(); p0[3] = project(p0[3])
    m.fit(p0=p0, max_estep=400, stop_gain=0.05)
    s = m.summary()
print(json.dumps(dict(name=name, mode=mode, err_g=s["gamma"] - tr["gamma"], err_d=s["delta"] - tr["delta"], ll=s["ll"],
                      e0=s["e0"], e1=s["e1"], sec=round(time.time() - t0))), flush=True)
