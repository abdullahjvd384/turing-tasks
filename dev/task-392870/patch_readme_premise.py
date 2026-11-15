"""One-off: premise text fixes of the second check-10 review (story, citations)."""
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "tasks" / "task-392870" / "README.md"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:70], s.count(a))
    s = s.replace(a, b)


rep("""Slower after-effects of news, over tens of minutes or hours (Joulin et al. 2008 find slow relaxation of volatility
after news jumps), are part of the base level in this model. *Reacting traders* see prints on the public tape and
react to trades by one linear rule, whatever the print's cause: no trader can tell from the tape whether a print was
news-driven, and the claimed linkage is no more than that. *Bursts* are one aggressive order filled against several
resting orders and cross-pair legs (Bouchaud, Bonart, Donier and Gould 2018).""",
    """The model has no slow after-effects of news: the base level is exogenous, and a level that rises after news is a
measured departure (Verification, premise sensitivity). *Reacting traders* see prints on the public tape and react to
trades by one linear rule; they cannot tell from the tape whether a print was news-driven, so the rule ignores the
print's cause. News is public, though, and the market reacts more strongly while it is fresh: every trade within
600 s after a news event evokes with weight `1 + kappa` (`kappa` 0.20 to 0.80 by dataset, stated at most 1),
whatever its cause. Reacting traders see the news feed for that, and no hidden linkage is needed. *Bursts* are one
decision sent by a bot as several marketable child orders within 2 s, on its pair and on the token's other pairs
(routing or hedging legs). Order splitting is documented (Bouchaud, Bonart, Donier and Gould 2018); the 2-s window
and the cross-pair share are assumptions.""")
rep("""| market-wide activity regimes of tens of minutes, co-moving pairs | Bacry, Mastromatteo and Muzy 2015 |""",
    """| market-wide activity regimes of tens of minutes, co-moving pairs | assumption (Bacry, Mastromatteo and Muzy 2015 for non-stationary Hawkes baselines) |""")
rep("""| attention-grabbing items for a token several times a day; attention predicts volume | Shen, Urquhart and Wang 2019 (attention and volume) |""",
    """| several attention-grabbing items a day for a small-cap token | assumption (Shen, Urquhart and Wang 2019: attention predicts Bitcoin volume) |""")
rep("""up to 5 % beyond 600 s | activity rises at the news and decays over minutes | Rambaldi, Pennesi and Lillo 2015 (news-driven exogenous intensity, FX) |""",
    """up to 5.2 % beyond 600 s | activity rises at the news and decays; the minutes scale is an assumption | Rambaldi, Pennesi and Lillo 2015 (approach: a news-driven exogenous intensity in a Hawkes model, FX) |""")
rep("""| sweeps and child orders within a second | Bouchaud et al. 2018 |""",
    """| child orders of one decision within seconds | Bouchaud et al. 2018 (order splitting); window and cross-pair share an assumption |""")
rep("""for the three pairs, news-driven decisions modulated neither by the time of day nor by the level, every trade
reacted to by the same linear rule (news-blind), an exogenous level, a complete record.""",
    """for the three pairs, news-driven decisions modulated neither by the time of day nor by the level, one after-news
boost with a sharp 600-s window, an exogenous level, a complete record.""")
rep("""- Joulin, A., Lefevre, A., Grunberg, D. and Bouchaud, J.-P. (2008). Stock price jumps: news and volume play a minor
  role. Wilmott Magazine, September/October, 1-7.
""", "")
p.write_text(s, encoding="utf-8", newline="\n")
print("ok")
