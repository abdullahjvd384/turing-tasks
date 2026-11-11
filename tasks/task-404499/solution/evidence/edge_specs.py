"""Class-edge specifications (v1.0.1: burst probability at the stated bound 0.5; v1.0.0 used 0.6 / 1.0,
outside the class stated since, see PROJECT_LOG section 14) (not graded; evidence for the Identifiability paragraph of the README).

Each pushes the stated class to its bounds at once:
  edge_1  every c_j = 2 s, gamma at both bounds; patient probability 0.7 (the bound) on every instrument with the
          shortest mean patience (exponential, 60 s: most patient decisions time out, pools are small); release
          delays piled at the 0.05-s floor (beta(1, 6) on the window), where the legs of the least bursty law
          (1 + Poisson(0.3) in 50 % of decisions, own instrument 0.6, delays piled at 0.01 s) crowd; level at the
          spread bound (sd = 0.9 x mean, log-sd 0.771) and at the correlation bound (jump, tau 1250 s).
  edge_2  every c_j = 20 s, gamma at both bounds; patient probability 0.7 with the longest mean patience (gamma(2),
          900 s: large pools); release delays piled at the 3-s cap (beta(6, 1)), where evocations crowd; bursts at
          the stated burst-probability bound 0.5 with geometric counts of mean 3.5 (variance 7.44), own instrument 0.6;
          log-OU level at the spread bound (tau 2200 s, the shortest that keeps corr(L(t), L(t+u)) >= 1 - u/1200 for u >= 30 s at this spread: margin +0.0012).
usage: python edge_specs.py OUT_DIR NAME K   (writes OUT_DIR with trades.csv, record.csv, truth.json; seed + 1000 K)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
import generate_data as G  # noqa: E402

EDGES = {
    "edge_1": dict(seed=7491, B=[[.24, .06, .03], [.05, .22, .06], [.04, .07, .24]], c=[2, 2, 2], g=[.4, .9, .4],
                   m=[.0012, .0012, .0012], amp=[.55, .55, .55], peak=[15, 15, 15],
                   level=dict(form="jump", sd=.771, tau=1250),
                   burst=dict(p=.5, law="poisson", nu=.3, mix=G.mixmat(.6, .2), delay=G.R("beta", a=1, b=4)),
                   q=[.7, .7, .7], patience=[G.P("exp", 60)] * 3, release=[G.R("beta", a=1, b=6)] * 3),
    "edge_2": dict(seed=7492, B=[[.15, .03, .03], [.03, .13, .03], [.03, .03, .15]], c=[20, 20, 20], g=[.9, .4, .9],
                   m=[.00075, .00075, .00075], amp=[.55, .55, .55], peak=[15, 15, 15],
                   level=dict(form="logou", sd=.771, tau=2200),
                   burst=dict(p=.5, law="geom", mean=3.5, mix=G.mixmat(.6, -.2), delay=G.R("unif")),
                   q=[.7, .7, .7], patience=[G.P("gamma", 900, k=2)] * 3, release=[G.R("beta", a=6, b=1)] * 3),
}

if __name__ == "__main__":
    out, name, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
    G.SPECS[name] = EDGES[name]
    rec = G.run_one(name, out, k)
    print(name, k, rec["n_trades"], round(rec["spectral_radius"], 3), [round(x, 3) for x in rec["released_fraction"]],
          [round(x, 3) for x in rec["timed_out_fraction"]])
