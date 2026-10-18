import json, glob
for f in sorted(glob.glob("p8_*.log")):
    for ln in open(f):
        p = ln.split(" ", 2)
        try: d = json.loads(p[2])
        except Exception: continue
        s = p[0].ljust(4) + p[1] + "  "
        for k in ("oracle", "oracle5", "oracle6", "a2g", "a2sm", "a3g"):
            if k in d: s += "%s %.4f  " % (k, d[k])
        s += "| nev %s t %s | %s" % (d.get("oracle_nev"), d.get("sec"), d.get("oracle_desc"))
        print(s[:260])
