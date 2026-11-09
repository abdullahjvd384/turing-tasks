"""Continue a probe fit from its end point with a larger iteration cap (convergence check)."""
import json, sys, time, numpy as np, gen, moments as M, probe
src, spec_name, mult, rep, maxiter = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rec = [json.loads(l) for l in open(src) if json.loads(l)["spec"] == spec_name and json.loads(l).get("mult") == mult
       and json.loads(l)["rep"] == rep and json.loads(l)["method"] == "ref"][-1]
spec = dict(gen.BENCH[spec_name]); spec["m"] = (np.asarray(spec["m"]) * mult).tolist()
sim = gen.simulate(spec, n_sess=20, seed=spec["seed"] + 1000 * rep)
P = M.Problem(sim["counts"], sim["mask"])
e = rec["est"]; x0 = M.pack(e["branching_matrix"], e["c"], e["gamma"], e["v"], e["tau"]); print("start nll", P.nll(x0), flush=True)
t = time.time(); est = M.estimate(sim["counts"], sim["mask"], x0=x0, maxiter=maxiter)
print("sec %.0f nit %d nll %.3f" % (time.time() - t, est["nit"], est["nll"]))
print("dA", np.round(np.array(est["branching_matrix"]) - np.array(sim["truth"]["A"]), 3).tolist())
print("err", probe.errors(est, sim["truth"]))
