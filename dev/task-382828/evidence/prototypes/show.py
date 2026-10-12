import json, sys
for l in open(sys.argv[1]):
    d = json.loads(l)
    if len(sys.argv) > 2 and sys.argv[2] not in d["variant"]:
        continue
    q = d["err_q"]
    print(d["spec"], str(d["rep"]).ljust(4), d["variant"].ljust(30), "%+.4f %+.3f | q %+.3f %+.3f %+.3f %+.3f | max %.3f %5.1fs" % (d["err_zp"], d["err_slope"], q[0][0], q[0][1], q[1][0], q[1][1], d["max_err_q"], d["sec"]))
