"""Convergence/timing test: EM (two starts) then capped L-BFGS polish. usage: ptest.py <name> <maxiter>"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393545")
sys.path[:0] = [os.path.join(TASK, "tests"), os.path.join(TASK, "solution")]
import generate_data as G
import estimate as O
name, maxiter = sys.argv[1], int(sys.argv[2])
p = G.SPECS[name]; tr = G.truth(p)
S, X = G.simulate(p)
cnt = [0]; orig = O.estep


def counted(*a):
    cnt[0] += 1
    return orig(*a)


O.estep = counted
out = []
for start in ("spread", "phase"):
    t0 = time.time(); cnt[0] = 0
    m = O.Model(S, X)
    m.fit(p0=O.phase_start(O.J_STATES, len(O.ALPHA_GRID)) if start == "phase" else None)
    em = dict(ll=m.ll, g=m.p[2], nE=cnt[0], sec=round(time.time() - t0))
    for k in range(maxiter // 50):
        ll0 = m.ll
        m.polish(maxiter=50)
        em[f"pol{(k + 1) * 50}"] = (round(m.ll, 3), round(m.p[2], 4), cnt[0], round(time.time() - t0))
        if m.ll - ll0 < 0.05:
            break
    s = m.summary()
    em.update(start=start, err_g=s["gamma"] - tr["gamma"], err_d=s["delta"] - tr["delta"])
    out.append(em)
    print(json.dumps(dict(name=name, **em)), flush=True)
