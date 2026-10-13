"""Per-type summary of a dev_ref2.py run. Usage: python summ_ref2.py RUNS.jsonl"""
import collections
import json
import statistics as st
import sys

d = collections.defaultdict(list)
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    d[(r["type"], r.get("K"))].append(r)
for t in sorted(d):
    e = [r["err"] for r in d[t]]
    print("T%d K=%s n=%d bias %+.4f sd %.4f worst %.4f | secs median %.0f max %.0f | structures %s | %s" % (
        t[0], t[1], len(e), st.mean(e), st.stdev(e) if len(e) > 1 else 0, max(map(abs, e)),
        st.median(r["seconds"] for r in d[t]), max(r["seconds"] for r in d[t]),
        collections.Counter((r["C"], r["R"]) for r in d[t]).most_common(),
        " ".join("%+.3f" % x for x in e)))
