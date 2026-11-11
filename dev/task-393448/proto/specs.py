"""Bench specifications for the kill-fast prototype (not shipped)."""
LOW = [(0.6, 3.2, 0.5), (0.4, 4.6, 0.6)]
MID = [(0.5, 4.5, 0.6), (0.5, 6.3, 0.5)]
HIGH = [(0.5, 6.6, 0.5), (0.5, 7.6, 0.45)]
HIGH2 = [(0.4, 5.8, 0.6), (0.6, 7.4, 0.5)]

SPECS = {
    "b1": dict(seed=901, A=[[.30, .10, .00], [.10, .25, .05], [.00, .12, .30]], c=[1.0, 2.5, 1.5], g=[1.2, 1.6, 1.4],
               m=[.0070, .0068, .0072], am=[1.0, .8, 1.2], ae=[.5, .4, .6], day=dict(sr=7.3, ss=16.4),
               level=dict(form="jump", sd=.55, tau=1800), reg=[LOW, MID, HIGH],
               alarm=dict(rate_h=4.5, w=[.4, .4, .2], mu=8.0, sd=.35),
               sil=dict(form="exp", psi0=.15, k=110.0)),
    "b2": dict(seed=902, A=[[.45, .05, .05], [.05, .40, .10], [.10, .05, .40]], c=[0.7, 2.0, 3.5], g=[1.1, 1.5, 1.9],
               m=[.0055, .0058, .0052], am=[.8, 1.0, .7], ae=[.6, .5, .4], day=dict(sr=7.2, ss=16.5),
               level=dict(form="logou", sd=.5, tau=2400), reg=[HIGH, LOW, MID],
               alarm=dict(rate_h=3.5, w=[.2, .5, .3], mu=7.9, sd=.3),
               sil=dict(form="ramp", psi0=.25, d1=60.0, d2=300.0)),
    "b3": dict(seed=903, A=[[.40, .10, .00], [.05, .25, .05], [.15, .10, .35]], c=[1.5, 1.0, 3.0], g=[1.4, 1.2, 1.7],
               m=[.0078, .0082, .0075], am=[1.2, 1.2, .9], ae=[.4, .4, .5], day=dict(sr=7.4, ss=16.3),
               level=dict(form="semimarkov", sd=.6, tau=2000), reg=[MID, HIGH2, HIGH],
               alarm=dict(rate_h=5.0, w=[.3, .3, .4], mu=8.1, sd=.35),
               sil=dict(form="logistic", psi0=.1, mid=110.0, wid=25.0)),
    "b4": dict(seed=904, A=[[.15, .00, .05], [.05, .15, .00], [.00, .05, .20]], c=[2.0, 1.2, 2.5], g=[1.5, 1.3, 1.8],
               m=[.0095, .0090, .0100], am=[1.0, 1.0, 1.0], ae=[.5, .5, .5], day=dict(sr=7.3, ss=16.4),
               level=dict(form="jump", sd=.5, tau=1500), reg=[LOW, HIGH, MID],
               alarm=dict(rate_h=4.5, w=[.5, .2, .3], mu=7.8, sd=.4),
               sil=dict(form="ramp", psi0=.05, d1=30.0, d2=200.0)),
    "b5": dict(seed=905, A=[[.30, .10, .00], [.10, .25, .10], [.00, .12, .30]], c=[3.5, 0.6, 1.5], g=[1.9, 1.1, 1.4],
               m=[.0068, .0066, .0064], am=[.6, 1.1, 1.3], ae=[.3, .6, .7], day=dict(sr=7.5, ss=16.3),
               level=dict(form="logou", sd=.55, tau=2000), reg=[HIGH2, MID, LOW],
               alarm=dict(rate_h=2.5, w=[.4, .3, .3], mu=8.2, sd=.3),
               sil=dict(form="exp", psi0=.3, k=180.0)),
    "b6": dict(seed=906, A=[[.40, .15, .00], [.00, .35, .15], [.15, .00, .40]], c=[0.8, 2.0, 3.2], g=[1.1, 1.5, 1.85],
               m=[.0068, .0068, .0068], am=[1.0, 1.0, 1.0], ae=[.5, .5, .5], day=dict(sr=7.2, ss=16.6),
               level=dict(form="semimarkov", sd=.6, tau=3000), reg=[MID, HIGH, HIGH2],
               alarm=dict(rate_h=4.0, w=[.3, .4, .3], mu=8.0, sd=.35),
               sil=dict(form="logistic", psi0=.2, mid=200.0, wid=50.0)),
}
