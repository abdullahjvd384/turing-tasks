import time, sys, json, numpy as np, gen2, pjc, pj, est, est_blocks as eb, p3
# gradient check
rng = np.random.default_rng(3)
hours, x, ls = gen2.simulate(3000, 0.10, [(8, "normal", 0.35, {}), (48, "normal", 0.35, {}), (400, "two", 0.3, {})], rng)
gap = np.concatenate([[1], np.diff(hours)]).astype(float)
m = pjc.Model(x, gap, [2, 2])
th = np.array([0.12, 0.3, -2.0, 0.6, 0.2, -4.5, 0.4, -0.3])
f, g = m.nll(th)
num = np.array([(m.nll(th + e)[0] - m.nll(th - e)[0]) / 2e-5 for e in np.eye(th.size) * 1e-5])
print("grad check max abs diff", np.abs(g - num).max(), np.round(g, 3), flush=True)
form = sys.argv[1]; n = int(sys.argv[2]); seed = int(sys.argv[3])
LEV = {
  "k4": [(8, "normal", 0.35, {}), (48, "normal", 0.35, {}), (400, "normal", 0.3, {}), (4000, "normal", 0.3, {})],
  "k4b": [(10, "two", 0.4, {"p": 0.3}), (60, "normal", 0.35, {}), (600, "normal", 0.3, {}), (8000, "normal", 0.25, {})],
  "k2": [(8, "normal", 0.4, {}), (3000, "normal", 0.4, {})],
}[form]
rng = np.random.default_rng(seed)
hours, x, ls = gen2.simulate(n, 0.10, LEV, rng)
gap = np.concatenate([[1], np.diff(hours)]).astype(float)
st, en = eb.spells(hours)
print("n", n, "spells", st.size, "mean spell", n / st.size, "span years", hours[-1] / 8766, "sd log s", ls.std(), flush=True)
o = {}
t = time.time(); b = pjc.greedy(x, gap, verbose=True); o["ref"] = b["xi"]; o["ref_C"] = len(b["Ks"]); o["t_ref"] = round(time.time() - t, 1)
print("ref", o, b["desc"], flush=True)
t = time.time(); b2 = pjc.greedy(x, np.ones(n), verbose=False); o["ref_index"] = b2["xi"]; o["ref_index_C"] = len(b2["Ks"]); o["t_refi"] = round(time.time() - t, 1)
print("ref_index", b2["xi"], b2["desc"], flush=True)
o["a2_index"], _, d = p3.agent_pj(x, [5, 5], [(300.0, 6.0), (60.0, 5.0)]); o["a2_index_d"] = [(q[0], q[1]) for q in d]
o["event_block"] = eb.block_scale_free(x, st, en)
ps, pe = eb.pairs_within(hours); o["pair_within"] = eb.block_scale_free(x, ps, pe)
o["pair_all"] = est.pair_ratio(x)
o["pot90"] = est.pot(x, 0.9)
print("RESULT", form, seed, json.dumps(o), flush=True)
