import sys, json, glob
for f in sorted(glob.glob("p2_*.log")):
    for ln in open(f):
        p = ln.split(" ", 2)
        try: d = json.loads(p[2])
        except Exception: continue
        print(p[0].ljust(12), p[1], "pair %.3f | h1n %.3f h1f %.3f | h2n %.3f h2ff %.3f | kbic %.3f K=%d" % (d["pair"], d["h1n"], d["h1f"], d["h2n"], d["h2nf"], d["kbic"], d["kbic_K"]),
              "| ll", round(d["h1n_ll"],1), round(d["h1f_ll"],1), round(d["h2n_ll"],1), round(d["h2nf_ll"],1), "| q2n", d["h2n_q"], "q2f", d["h2nf_q"], "sec", round(d["sec"]))
