"""v2 bench specs (hardening pilot): heavy bursts, fast + long-tail kernels, faster levels. 30-day records."""
import sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import gen as G
M3, R = G.M3, G.R
P = {
 "p1": dict(seed=7101, days=30, B=[[.20, .04, .03], [.05, .17, .04], [.03, .05, .19]], c=[2.5, 8, 18], g=[.85, .6, .42],
            m=[.0016, .0015, .0017], amp=[.5, .45, .55], peak=[15, 14, 16], level=dict(form="jump", sd=.75, tau=1400),
            burst=dict(p=.45, law="geom", mean=3.5, mix=M3((.78, .12, .10), (.10, .75, .15), (.12, .13, .75)), delay=R("exp", scale=.5))),
 "p2": dict(seed=7102, days=30, B=[[.18, .03, .04], [.04, .20, .03], [.05, .04, .16]], c=[16, 2.2, 6], g=[.45, .9, .65],
            m=[.0015, .0016, .0016], amp=[.45, .6, .5], peak=[16, 15, 17], level=dict(form="logou", sd=.75, tau=1300),
            burst=dict(p=.5, law="poisson", nu=2.5, mix=M3((.80, .10, .10), (.12, .72, .16), (.10, .15, .75)), delay=R("unif"))),
 "p3": dict(seed=7103, days=30, B=[[.16, .05, .02], [.12, .14, .04], [.10, .04, .15]], c=[3, 12, 20], g=[.8, .5, .4],
            m=[.0018, .0014, .0015], amp=[.5, .55, .45], peak=[14, 15, 16], level=dict(form="semimarkov", sd=.75, tau=1500),
            burst=dict(p=.4, law="fixed", nmax=9, mix=M3((.70, .18, .12), (.15, .68, .17), (.10, .20, .70)), delay=R("beta", a=2, b=3))),
 "p4": dict(seed=7104, days=30, B=[[.15, .03, .03], [.04, .19, .10], [.03, .12, .17]], c=[20, 2, 9], g=[.4, .85, .55],
            m=[.0018, .0015, .0016], amp=[.4, .5, .55], peak=[15, 16, 14], level=dict(form="jump", sd=.72, tau=1300),
            burst=dict(p=.42, law="poisson", nu=3.0, mix=M3((.65, .20, .15), (.10, .80, .10), (.12, .18, .70)), delay=R("exp", scale=.3))),
 "p5": dict(seed=7105, days=30, B=[[.19, .06, .04], [.05, .16, .06], [.04, .06, .15]], c=[18, 2.5, 5], g=[.42, .8, .7],
            m=[.0015, .0017, .0016], amp=[.55, .45, .5], peak=[13, 15, 17], level=dict(form="logou", sd=.75, tau=1500),
            burst=dict(p=.38, law="geom", mean=4.5, mix=M3((.72, .14, .14), (.16, .70, .14), (.10, .10, .80)), delay=R("unif"))),
 "p6": dict(seed=7106, days=30, B=[[.14, .03, .12], [.03, .15, .10], [.02, .03, .19]], c=[4, 15, 2.2], g=[.7, .45, .9],
            m=[.0014, .0015, .0018], amp=[.5, .4, .6], peak=[16, 14, 15], level=dict(form="semimarkov", sd=.75, tau=1600),
            burst=dict(p=.45, law="fixed", nmax=10, mix=M3((.75, .10, .15), (.12, .74, .14), (.18, .12, .70)), delay=R("exp", scale=.4))),
}
TARGET = dict(p1=.66, p2=.70, p3=.68, p4=.72, p5=.64, p6=.70)
for k, v in P.items():
    r = max(abs(np.linalg.eigvals(G.trade_matrix(v))))
    v["B"] = (np.asarray(v["B"]) * TARGET[k] / r).round(4).tolist()
G.SPECS.update(P)
SLOW = dict(q1=(5000, .6), q2=(4000, .55), q3=(6000, .6), q4=(4500, .65), q5=(5500, .6), q6=(4000, .6))
for k, (tau, sd) in SLOW.items():
    v = P["p" + k[1:]]
    G.SPECS[k] = dict(v, seed=v["seed"] + 100, level=dict(v["level"], tau=tau, sd=sd))
if __name__ == "__main__":
    for k in (sys.argv[1:] or P):
        A = G.trade_matrix(P[k]); print(k, "rho", round(max(abs(np.linalg.eigvals(A))), 3), "Mdiag", np.round(np.diag(A @ np.linalg.inv(np.asarray(P[k]["B"]))) - 1, 2))
