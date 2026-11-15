"""One-off: carry the news boost (kappa) into science_controls.py, edge_specs.py and premise_sensitivity.py."""
from pathlib import Path

EV = Path(__file__).resolve().parents[2] / "tasks" / "task-392870" / "solution" / "evidence"


def patch(name, pairs):
    p = EV / name
    s = p.read_text(encoding="utf-8")
    for a, b in pairs:
        assert s.count(a) == 1, (name, a[:70], s.count(a))
        s = s.replace(a, b)
    p.write_text(s, encoding="utf-8", newline="\n")
    print("patched", name)


patch("science_controls.py", [
    ("""  nonews      #393492's model: bursts with cause inheritance, the stated C x D factor level, no news layer
              (every exogenous decision is base flow)""",
     """  nonews      no news layer: bursts with cause inheritance and the stated C x D factor level, exact (every
              exogenous decision is base flow, no after-news reactivity)
  noboost     the news layer kept, but reactions are news-blind (kappa fixed at 0)"""),
    ('''METHODS = ("nonews", "fastlevel", "detect", "noburst", "noinherit", "nolevel", "smoother_s3", "smoother_s15")''',
     '''METHODS = ("nonews", "noboost", "fastlevel", "detect", "noburst", "noinherit", "nolevel", "smoother_s3",
           "smoother_s15")'''),
    ('''    kw = {"nonews": dict(news=False), "fastlevel": dict(news=False, level_model=FastLevel),''',
     '''    kw = {"nonews": dict(news=False), "noboost": dict(boost=False),
          "fastlevel": dict(news=False, level_model=FastLevel),'''),
])

patch("edge_specs.py", [
    ("""          level at the spread bound (sd / mean 0.82), fastest regimes (1500 s)""",
     """          level at the spread bound (sd / mean 0.82), fastest regimes (1500 s); the strongest after-news reactivity
          (kappa = 1, B scaled by 1 / 1.3 to keep the trade count)"""),
    ("""          the window (beta(4, 1)); log-OU level""",
     """          the window (beta(4, 1)); log-OU level; no after-news reactivity (kappa = 0, the lower bound)"""),
    ("""        seed=9301, B=[[.16, .04, .03], [.04, .15, .03], [.03, .04, .16]],""",
     """        seed=9401, kappa=1.0, B=[[.123, .031, .023], [.031, .115, .023], [.023, .031, .123]],"""),
    ("""        seed=9302, B=[[.14, .05, .03], [.05, .14, .03], [.03, .05, .14]],""",
     """        seed=9402, kappa=0.0, B=[[.14, .05, .03], [.05, .14, .03], [.03, .05, .14]],"""),
])

patch("premise_sensitivity.py", [
    ("""  newsreact   reactions are 1.5 times stronger (B x 1.5) for trades within 600 s after a news event""",
     """  smoothboost the after-news reactivity decays smoothly instead of ending at 600 s: a trade evokes with
              1 + kappa exp(-(t - tau) / 600) after the latest news event at tau (same area as the stated window)"""),
    ("""For newsreact the stated matrix A is no longer the average response: a trade inside a 600-s after-news window evokes
1.5 B, so the summary also reports the errors against the effective matrix A (1 + 0.5 s), s the share of trades in
such windows (re-simulated with the same seed). The realised fractions need no adjustment.""",
     """Every variant keeps the stated after-news reactivity (1 + kappa within 600 s) except smoothboost, which replaces
its shape."""),
    ("""            mult = 1.0
            if variant == "newsreact":
                p = np.searchsorted(tau, tk, side="right") - 1
                if p >= 0 and tk - tau[p] <= 600.0:
                    mult = 1.5""",
     """            kap = float(spec["kappa"])
            p = np.searchsorted(tau, tk, side="right") - 1
            if variant == "smoothboost":
                mult = 1.0 + (kap * np.exp(-(tk - tau[p]) / 600.0) if p >= 0 else 0.0)
            else:
                mult = 1.0 + kap if (p >= 0 and tk - tau[p] <= G.NEWS_WINDOW) else 1.0"""),
    ("""    for v in ("latency", "machine", "diurnal", "newslevel", "newsreact"):""",
     """    for v in ("latency", "machine", "diurnal", "newslevel", "smoothboost"):"""),
    ("""            row(v, At, tr["spectral_radius"])
            if v == "newsreact":""", """            row(v, At, tr["spectral_radius"])
            if False:"""),
])
