"""Class-edge attack (news-spike-reflexivity, task 392870): two specifications at the edges of the stated class,
two realisations each (seed offsets 0 and 1), fitted by the reference, both correct alternatives and the no-news
control (dev runner). Not graded; reported in README (Identifiability) and edge_stress.txt.

  edge_1  news profile AT the stated cap (exponential, mean 30 s: psi(0) = 1/30 per s), news size variance exactly 3
          (lognormal, log-sd sqrt(ln 4)), few large events (3 per day, 48 news-driven decisions per event); every
          c_j = 2 s, gamma at both bounds (0.4, 0.9) and in between; the least bursty law (p 0.6, 1 + Poisson(0.3));
          level at the spread bound (sd / mean 0.82), fastest regimes (1500 s); the strongest after-news reactivity
          (kappa = 0.9, the stated bound; B scaled by 1 / 1.27 to keep the trade count)
  edge_2  the strongest overlap of news and evocation: every c_j = 20 s with the heaviest tail (gamma 0.4), a
          heavy-tailed news profile at the cap (pareto, theta 28 s, beta 1.9: 6 % of the response beyond 600 s),
          many small events (20 per day, 4.5 decisions per event, exponential sizes); legs piled up at the end of
          the window (beta(4, 1)); log-OU level; no after-news reactivity (kappa = 0, the lower bound)
usage: python edge_specs.py OUT_DIR       (writes OUT_DIR/edge_<k>_k<offset>/ with truth.json)
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "tests"))
import generate_data as G  # noqa: E402

DAY = G.DAY
EDGE = {
    "edge_1": dict(
        seed=9403, kappa=0.9, B=[[.126, .031, .024], [.031, .118, .024], [.024, .031, .126]], c=[2.0, 2.0, 2.0], g=[.4, .9, .65],
        m=[.00095, .00095, .00095], a=[.5, .5, .5], h=[15, 15, 15],
        C=dict(form="jump", sd=0.65, tau=1500), Dq=dict(form="jump", sd=0.32, tau=1500),
        news=dict(rate=3 / DAY, size="lognormal", sd=1.1774100225154747, load=[16.0, 16.0, 16.0], profile="exp",
                  theta=30.0),
        burst=dict(p=.6, law="poisson", nu=0.3, delay="unif",
                   mix=G._rows((.8, .1, .1), (.1, .8, .1), (.1, .1, .8)))),
    "edge_2": dict(
        seed=9402, kappa=0.0, B=[[.14, .05, .03], [.05, .14, .03], [.03, .05, .14]], c=[20.0, 20.0, 20.0], g=[.4, .4, .4],
        m=[.00095, .00090, .00095], a=[.4, .4, .4], h=[16, 16, 16],
        C=dict(form="logou", sd=0.62, tau=2400), Dq=dict(form="logou", sd=0.30, tau=2400),
        news=dict(rate=20 / DAY, size="exp", load=[1.5, 1.5, 1.5], profile="pareto", theta=28.0, beta=1.9),
        burst=dict(p=.3, law="geom", nm=3.0, delay="beta", ba=4.0, bb=1.0,
                   mix=G._rows((.75, .15, .10), (.12, .76, .12), (.10, .14, .76)))),
}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name, spec in EDGE.items():
        for off in (0, 1):
            rec = G.run_one(name, out / f"{name}_k{off}", off, spec=spec)
            print(name, off, rec["n_trades"], rec["news_profile_max"], rec["spectral_radius"],
                  [round(x, 3) for x in rec["news_fraction"]], [round(x, 3) for x in rec["endogenous_fraction"]])
