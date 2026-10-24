"""Generate one dataset from a spec with the task generator, run the reference, compare with truth."""
import json, sys, time, subprocess, importlib.util
from pathlib import Path
import numpy as np
TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-393534"
spec_mod = importlib.util.spec_from_file_location("gd", TASK / "tests" / "generate_data.py")
gd = importlib.util.module_from_spec(spec_mod); spec_mod.loader.exec_module(gd)

SPECS = {
 "regimes": dict(seed=101, days=40, open_minutes=600.0,
    roster=dict(block=120.0, counters=[3, 5, 8], probs=[0.4, 0.3, 0.3]),
    lam=dict(form="regimes", levels=[0.4, 1.2, 2.6], dwell=[20.0, 12.0, 10.0],
             jump=[[0, .7, .3], [.6, 0, .4], [.5, .5, 0]], pi=[.45, .35, .2]),
    b=dict(kind="logistic", top=0.97, mid=6.0, scale=1.5, floor=0.03),
    patience=dict(kind="lognormal", med=8.0, sd=0.7), service=dict(kind="lognormal", mean=3.0, sd=0.6)),
 "walk": dict(seed=102, days=40, open_minutes=600.0,
    roster=dict(block=120.0, counters=[3, 4, 7], probs=[0.35, 0.35, 0.3]),
    lam=dict(form="walk", lo=0.3, hi=2.8, n=8, dwell=7.0, redraw=0.12),
    b=dict(kind="linear", top=0.95, slope=0.09, floor=0.03),
    patience=dict(kind="weibull", scale=10.0, shape=1.6), service=dict(kind="gamma", shape=2.0, mean=3.0)),
 "waves": dict(seed=103, days=40, open_minutes=600.0,
    roster=dict(block=120.0, counters=[3, 5, 8], probs=[0.4, 0.3, 0.3]),
    lam=dict(form="waves", p_wave=0.25, wave_levels=[2.2, 2.9], wave_shape=3.0, wave_mean=12.0,
             calm_levels=[0.4, 0.8], calm_shape=2.0, calm_mean=25.0),
    b=dict(kind="geometric", top=0.98, ratio=0.82, floor=0.03),
    patience=dict(kind="mixture", w=0.4, med1=3.0, sd1=0.5, med2=15.0, sd2=0.5), service=dict(kind="lognormal", mean=3.0, sd=0.5)),
 "twofactor": dict(seed=104, days=40, open_minutes=600.0,
    roster=dict(block=120.0, counters=[3, 6], probs=[0.5, 0.5]),
    lam=dict(form="twofactor", slow_levels=[0.5, 0.9, 1.4], fast_levels=[0.8, 2.0], p_fast_hi=0.3,
             slow_dwell=60.0, fast_dwell=[15.0, 8.0]),
    b=dict(kind="step", top=0.96, at=4, drop=0.7, floor=0.03),
    patience=dict(kind="gamma", shape=2.0, mean=9.0), service=dict(kind="gamma", shape=3.0, mean=3.2)),
}

if __name__ == "__main__":
    name = sys.argv[1]
    base, _, mod = name.partition(":")
    sp = dict(SPECS[base])
    for kv in filter(None, mod.split(",")):
        k, v = kv.split("=")
        sp[k] = int(v)
    out = Path(__file__).parent / "t1" / name.replace(":", "_").replace(",", "_").replace("=", "")
    t0 = time.time()
    rows, B, A, rost = gd.simulate(sp)
    gd.write_dataset(rows, rost, sp, out)
    bf = gd.make_b(sp["b"])
    truth = {"lost_share": B / A, "join_2": bf(2), "join_6": bf(6)}
    ns = sum(r[4] is None for r in rows)
    print(f"{name}: tickets {len(rows)} no-shows {ns} lost {B} share {B/A:.4f} b2 {bf(2):.3f} b6 {bf(6):.3f} (gen {time.time()-t0:.0f}s)", flush=True)
    t0 = time.time()
    script = sys.argv[2] if len(sys.argv) > 2 else str(TASK / "solution" / "estimate.py")
    r = subprocess.run([sys.executable, script, "--data-dir", str(out), "--output", str(out / "est.json")], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-3000:]); sys.exit(1)
    est = json.loads((out / "est.json").read_text())
    print(f"  {time.time()-t0:.0f}s  " + "  ".join(f"{k} {est[k]:.4f} (err {est[k]-truth[k]:+.4f})" for k in truth), flush=True)
