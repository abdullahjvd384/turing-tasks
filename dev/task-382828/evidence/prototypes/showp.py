import json, sys
for f in sys.argv[1:]:
    for l in open(f):
        if not l.startswith("{"): continue
        d = json.loads(l)
        if "est" not in d:
            print("--", d["spec"], "n", d["n"], "truth", d["truth_q"], "extra", d.get("truth_q_extra")); continue
        if "error" in d:
            print("   %-10s ERROR %s" % (d["est"], d["error"][:80])); continue
        q = d["err_q"]; flat = [x for r in q for x in r]
        print("   %-10s rep %s zp %+.4f slope %+.3f | q " % (d["est"], d["rep"], d["err_zp"], d["err_slope"]) + " ".join("%+.3f" % x for x in flat) + " | max %.3f | %ds" % (d["max_err_q"], d["sec"]))
