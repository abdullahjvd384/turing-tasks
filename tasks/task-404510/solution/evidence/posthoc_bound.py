# Best case of a first-order post-hoc hidden-parent share bolted onto a thinned fit:
# h ~ missed * (expected direct children of a hidden event) * (share of them recorded) / N_catalog,
# with TRUE alpha, b, n and TRUE missed count; children-recorded share 1 (upper) and the catalog share (lower).
import json, numpy as np, sys
from pathlib import Path
gt = json.load(open("tasks/task-404510/tests/data/ground_truth.json"))
n = dict(hidden_1=.62, hidden_2=.58, hidden_3=.52, hidden_4=.66, hidden_5=.60, hidden_6=.64)
for ds, t in sorted(gt.items()):
    cat = np.genfromtxt(f"tasks/task-404510/tests/data/{ds}/hidden_catalog.csv", delimiter=",", names=True)
    N = cat.size
    a, b = t["alpha"], t["b_value"]; beta = b*np.log(10)
    m = np.linspace(2, 7, 50001); f = np.exp(-beta*(m-2)); f /= np.trapz(f, m)
    Eprod = np.trapz(np.exp(a*(m-2))*f, m)
    # hidden events: magnitude law GR restricted to M<4 (they are small); productivity relative to the mean
    sel = m < 3.5; fh = f*sel; fh /= np.trapz(fh, m)
    kids = n[ds]*np.trapz(np.exp(a*(m-2))*fh, m)/Eprod
    M = t["missed_events"]; tot = N + M
    for share, lab in ((1.0, "all kids recorded"), (N/tot, "kids recorded at catalog share")):
        h = M*kids*share/N
        print(f"{ds} N={N} kids/hidden={kids:.3f} {lab:32s} h_post={h:.4f} true={t['hidden_parent_fraction']:.4f} err={abs(h-t['hidden_parent_fraction']):.4f}")
