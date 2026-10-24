import sys, time, numpy as np
sys.path.insert(0, "tasks/task-393545/solution")
import estimate as E
if __name__ == "__main__":
    x, d, prog, sch = E.read("dev/task-393545/work/hidden_6")
    x, d = x[:150], d[:150]
    t0 = time.time(); model, th, post = E.fit(x, d, prog); t1 = time.time()
    seq = [E._start((x, d, prog, b, s)) for b, s in E.STARTS]; t2 = time.time()
    fun_seq, th_seq = min(seq, key=lambda r: r[0])
    lik = E.Likelihood(model, x, d, prog)
    f_par = lik(th)[0]; post_par = lik.post.copy(); f_seq = lik(th_seq)[0]; post_seq = lik.post.copy()
    print("parallel", round(t1 - t0), "s; sequential", round(t2 - t1), "s; nll parallel", f_par, "sequential", f_seq,
          "start values", [round(r[0], 6) for r in seq])
    print("prediction parallel", E.predict(model, th, post_par, sch), "sequential", E.predict(model, th_seq, post_seq, sch))
