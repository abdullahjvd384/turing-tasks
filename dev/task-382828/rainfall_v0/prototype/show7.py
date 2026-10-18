import json, glob
for f in sorted(glob.glob("p7_*.log")):
    for ln in open(f):
        p = ln.split(" ", 2)
        try: d = json.loads(p[2])
        except Exception: continue
        s = p[0].ljust(8) + p[1] + "  "
        for k in ("oracle", "a2g", "a2sm", "a3g", "sieve"):
            if k in d: s += "%s %.4f  " % (k, d[k])
        s += "| or_nev %s t %s | %s" % (d.get("oracle_nev"), d.get("sec"), d.get("oracle_desc"))
        print(s[:230])
