"""Every stated range of instruction.md checked against the generator (tests/generate_data.py) and the generated
files of #392708. usage: python facts.py TASK_DIR OUT.txt"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load(task):
    spec = importlib.util.spec_from_file_location("gen", Path(task) / "tests" / "generate_data.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    return G


def count_var(bl):
    p = bl["p"]
    if bl["law"] == "poisson":
        m1 = 1 + bl["nu"]; m2 = bl["nu"] + m1 ** 2
    elif bl["law"] == "geom":
        q = 1.0 / bl["nmean"]; m1 = bl["nmean"]; m2 = (1 - q) / q ** 2 + m1 ** 2
    else:
        k = np.arange(1, bl["nmax"] + 1); m1 = k.mean(); m2 = (k ** 2).mean()
    return p * m2 - (p * m1) ** 2


def main(task, out):
    G = load(task)
    task = Path(task)
    L = ["Stated facts of instruction.md against tests/generate_data.py and the generated files", ""]
    hours = np.linspace(0, 24, 24 * 120 + 1)
    rows = []
    for name, sp in G.SPECS.items():
        ratio = 0.0
        for i in range(3):
            s = G.daily_shape(hours, sp["shape"][i])
            for a in range(0, 24 * 120, 10):
                seg = s[a:a + 121]
                ratio = max(ratio, seg.max() / seg.min())
        form, sd, tau = sp["level"]
        cv = np.sqrt(np.exp(sd * sd) - 1.0)
        if form == "logou":
            kap = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1.0)
            s1 = 1200 * kap / tau
            corr = f"logou: corr >= 1 - (u + 10) {kap / tau:.3e} >= 1 - u/1200 for u >= {10 * s1 / (1 - s1):.1f} s"
        else:
            corr = f"{form}: corr = P(no switch in u) >= 1 - u/{tau:.0f} >= 1 - u/1200"
        if name.startswith("dev"):
            folder = task / "environment" / "data" / name.split("/")[1]
            fn = folder / "trades.csv"
        else:
            folder = task / "tests" / "data" / name.split("/")[1].replace("dataset_", "hidden_")
            fn = folder / "hidden_trades.csv"
        tr = pd.read_csv(fn)
        rows.append((name, len(tr)))
        L.append(f"{name:17s} trades {len(tr):6d}; values min {tr['value'].min():.4f} max {tr['value'].max():.2f}; "
                 f"alpha {sp['alpha']:.2f}; c {min(sp['c'])}-{max(sp['c'])} s, gamma {min(sp['g'])}-{max(sp['g'])}; "
                 f"shape max/min within an hour {ratio:.3f} (<= 1.8); level SD/mean {cv:.3f} (<= 0.9); "
                 f"later-trade count variance {count_var(sp['burst']):.2f} (<= 10); {corr}")
    dev = [n for name, n in rows if name.startswith("dev")]
    hid = [n for name, n in rows if name.startswith("hidden")]
    L += ["", f"development trades {min(dev)}-{max(dev)}; additional (hidden) trades {min(hid)}-{max(hid)}; "
              f"largest hidden / largest development = {max(hid) / max(dev):.3f}"]
    al = [sp["alpha"] for n, sp in G.SPECS.items()]
    L.append(f"alpha over all datasets {min(al):.2f}-{max(al):.2f} (stated 0.25-0.75)")
    L += ["", "Premise figures from the simulator (cause and role labels; seeds as shipped)"]
    for name, sp in G.SPECS.items():
        t, i, v, e, r = G.simulate(sp, np.random.default_rng(sp["seed"]))
        overlap = max(np.mean(np.diff(t[(r == 0) & (i == k)]) <= 2.0) for k in range(3))
        mix = np.asarray(sp["burst"]["mix"])
        L.append(f"{name:17s} later-trade share {r.mean():.3f}; hedge legs (later trades on another pair) "
                 f"{1 - np.diag(mix).mean():.2f} of later trades (mixing matrix); primary trades within 2 s of the "
                 f"previous primary on the same pair <= {overlap:.3f}; log-sd of values {np.log(v).std():.2f}")
    Path(out).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
