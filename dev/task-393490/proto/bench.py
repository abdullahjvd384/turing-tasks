import numpy as np, time, numba as nb
import ref
n=89; K=60000; T=5
rng=np.random.default_rng(0)
x=np.linspace(-5,25,n); ys=rng.normal(5,8,K*T)
P=np.abs(rng.random((T,n,n))); P/=P.sum(2,keepdims=True); pi=np.ones((T,n))/n
starts=np.arange(T)*K; lens=np.full(T,K)
for th in [1,4]:
    nb.set_num_threads(th)
    ref.fb_all(ys[:1000], starts[:1]*0, np.array([1000]), x, 1.0, P, pi, 29, np.arange(1))
    t=time.time(); ref.fb_all(ys, starts, lens, x, 1.0, P, pi, 29, np.arange(T)); print(th, time.time()-t, flush=True)
