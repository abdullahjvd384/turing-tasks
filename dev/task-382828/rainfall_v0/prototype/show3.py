import sys, json, glob
for f in sorted(glob.glob("p3_*.log")):
    for ln in open(f):
        p = ln.split(" ", 2)
        try: d = json.loads(p[2])
        except Exception: continue
        s = p[0].ljust(7) + p[1] + " "
        for k in ("ref", "pair", "a1", "a2", "h1u", "kbic", "tied"):
            if k in d: s += "%s %.3f  " % (k, d[k])
        s += "| C=%s K=%s t_ref=%s " % (d.get("ref_C"), d.get("kbic_K"), d.get("t_ref"))
        s += "trace " + " ".join("%d:%.3f" % (a, b) for a, b, c in d.get("ref_trace", []))
        s += " | ref_desc " + str(d.get("ref_desc")) + " a2 " + str(d.get("a2_d"))
        print(s)
