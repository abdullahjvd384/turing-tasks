import json, sys
from pathlib import Path
gt = json.load(open(sys.argv[1])); run = Path(sys.argv[2])
T = dict(alpha=0.085, b_value=0.015, triggered_fraction=0.080, missed_events=0.145, hidden_parent_fraction=float(sys.argv[3]))
for tag in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["oracle","ind","exact","naive","thinned","nolevel","smoother_w2","smoother_w20","highcut"]):
    line=[]; npass=0; nfiles=0
    for ds in sorted(gt):
        f = run/f"{tag}_{ds}.json"
        if not f.exists(): line.append(f"{ds[-1]}:--"); continue
        e = json.loads(f.read_text()); t = gt[ds]; nfiles+=1
        bad=[k[:5] for k in T if (abs(e[k]-t[k])/(t[k] if k=="missed_events" else 1)) > T[k]]
        line.append(f"{ds[-1]}:{'ok' if not bad else ','.join(bad)}"); npass += not bad
    print(f"{tag:13s} files ok {npass}/{nfiles}  " + "  ".join(line))
