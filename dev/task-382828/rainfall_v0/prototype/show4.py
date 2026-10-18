import sys, json, glob
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "p4_*.log")):
    for ln in open(f):
        p = ln.split(" ", 2)
        try: d = json.loads(p[2])
        except Exception: continue
        s = p[0].ljust(7) + p[1] + " "
        for k in ("ref", "refc", "pair", "a2", "a2ar", "a3", "kbic"):
            if k in d: s += "%s %.3f  " % (k, d[k])
        s += "| C=%s K=%s t=%s " % (d.get("ref_C"), d.get("kbic_K"), d.get("sec"))
        s += "| ref " + str(d.get("ref_desc")) + " refc " + str(d.get("refc_desc")) + " a2 " + str(d.get("a2_d")) + " a3 " + str(d.get("a3_d"))
        print(s)
