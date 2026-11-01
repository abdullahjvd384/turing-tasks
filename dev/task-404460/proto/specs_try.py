import numpy as np, copy, gen
def mix(d):
    o=(1-d)/2; return [[d,o,o],[o,d,o],[o,o,d]]
S = {
 "dev/dataset_1": dict(seed=51, B=[[.13,.04,.00],[.04,.11,.03],[.00,.05,.12]], c=[4,9,6], g=[.5,.7,.6], m=[.0016,.0015,.0016], amp=[.6,.4,.7], peak=[15,16,14], level=dict(form="jump",sd=.6,tau=1800), burst=dict(pi=[.10,.05,.80],law="poisson",nu=2.0,mix=mix(.8),delay="exp",scale=.6)),
 "dev/dataset_2": dict(seed=52, B=[[.15,.03,.03],[.03,.13,.04],[.04,.03,.13]], c=[3,7,14], g=[.4,.6,.8], m=[.0013,.0014,.0013], amp=[.5,.7,.4], peak=[16,15,17], level=dict(form="logou",sd=.55,tau=2400), burst=dict(pi=[.14,.07,.75],law="geom",nmean=3.0,mix=mix(.7),delay="unif")),
 "dev/dataset_3": dict(seed=53, B=[[.10,.09,.00],[.03,.06,.03],[.07,.05,.11]], c=[5,3.5,11], g=[.6,.45,.75], m=[.0017,.0018,.0016], amp=[.9,.9,.7], peak=[14,15,16], level=dict(form="semimarkov",sd=.65,tau=2000), burst=dict(pi=[.08,.04,.82],law="fixed",nmax=6,mix=mix(.85),delay="beta",a=2.0,b=3.0)),
 "hidden/dataset_1": dict(seed=4601, B=[[.13,.03,.05],[.05,.12,.00],[.03,.08,.11]], c=[3,6,4], g=[.5,.7,.6], m=[.0015,.0015,.0016], amp=[.7,.5,.8], peak=[15,14,16], level=dict(form="jump",sd=.6,tau=2700), burst=dict(pi=[.12,.06,.78],law="poisson",nu=2.0,mix=mix(.75),delay="exp",scale=.5)),
 "hidden/dataset_2": dict(seed=4602, B=[[.17,.03,.00],[.03,.14,.03],[.00,.03,.15]], c=[2.5,5,12], g=[.42,.6,.85], m=[.0012,.0013,.0012], amp=[.4,.6,.5], peak=[17,16,15], level=dict(form="logou",sd=.65,tau=3000), burst=dict(pi=[.15,.08,.72],law="geom",nmean=2.8,mix=mix(.8),delay="unif")),
 "hidden/dataset_3": dict(seed=4603, B=[[.12,.07,.00],[.09,.13,.00],[.00,.00,.05]], c=[4,3,8], g=[.55,.45,.7], m=[.0016,.0014,.0024], amp=[.9,.8,.6], peak=[14,15,13], level=dict(form="semimarkov",sd=.6,tau=1600), burst=dict(pi=[.07,.04,.85],law="fixed",nmax=8,mix=mix(.6),delay="beta",a=3.0,b=2.0)),
 "hidden/dataset_4": dict(seed=4604, B=[[.12,.00,.04],[.04,.12,.00],[.00,.04,.14]], c=[5,3,7], g=[.6,.5,.7], m=[.0019,.0018,.0020], amp=[.6,.6,.6], peak=[15,15,15], level=dict(form="jump",sd=.55,tau=1500), burst=dict(pi=[.12,.05,.80],law="poisson",nu=1.5,mix=mix(.85),delay="exp",scale=.8)),
 "hidden/dataset_5": dict(seed=4605, B=[[.14,.05,.00],[.05,.11,.05],[.00,.06,.14]], c=[9,2.5,4], g=[.8,.45,.6], m=[.0019,.0018,.0018], amp=[.3,.7,.9], peak=[12,18,15], level=dict(form="logou",sd=.6,tau=2000), burst=dict(pi=[.06,.03,.80],law="geom",nmean=3.2,mix=mix(.6),delay="unif")),
 "hidden/dataset_6": dict(seed=4606, B=[[.03,.17,.00],[.00,.03,.17],[.17,.00,.03]], c=[2.2,6,16], g=[.45,.65,.88], m=[.0014,.0014,.0014], amp=[.8,.8,.8], peak=[16,16,16], level=dict(form="semimarkov",sd=.7,tau=3600), burst=dict(pi=[.10,.06,.80],law="fixed",nmax=6,mix=mix(.8),delay="exp",scale=.4)),
}
if __name__=="__main__":
    for n,s in S.items():
        lam,A=gen.stationary(s); K=gen.next_generation(s)
        rk=max(abs(np.linalg.eigvals(K))); ra=max(abs(np.linalg.eigvals(A)))
        print(f"{n:17s} R={rk:.3f} rhoAavg={ra:.3f} gap={rk-ra:.3f} varn={gen.burst_var(s['burst']):.1f} trades~{lam.sum()*gen.T_END:.0f}")
