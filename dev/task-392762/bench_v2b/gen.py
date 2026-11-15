"""Bench v2b (not shipped): the v1.1 specifications with a STRONGER common level factor (within the stated class:
CV of L_i <= 0.9, each factor corr >= 1 - u/1200 from 30 s), seed offset 9 as bench v2.
usage: python bench_v2b/gen.py   (writes bench_v2b/data/<spec>_k9)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tasks" / "task-392762" / "tests"))
import generate_data as G  # noqa: E402

LEV = {
    "dev/dataset_1": (dict(form="jump", sd=.60, tau=2000), dict(form="logou", sd=.35, tau=2400)),
    "dev/dataset_2": (dict(form="logou", sd=.62, tau=2200), dict(form="semimarkov", sd=.30, tau=2400)),
    "dev/dataset_3": (dict(form="semimarkov", sd=.55, tau=1600), dict(form="jump", sd=.40, tau=2400)),
    "hidden/dataset_1": (dict(form="jump", sd=.62, tau=1800), dict(form="jump", sd=.35, tau=2700)),
    "hidden/dataset_2": (dict(form="logou", sd=.65, tau=2200), dict(form="logou", sd=.35, tau=3000)),
    "hidden/dataset_3": (dict(form="semimarkov", sd=.60, tau=1500), dict(form="logou", sd=.38, tau=2400)),
    "hidden/dataset_4": (dict(form="jump", sd=.58, tau=1500), dict(form="semimarkov", sd=.40, tau=2400)),
    "hidden/dataset_5": (dict(form="logou", sd=.60, tau=2000), dict(form="jump", sd=.35, tau=3000)),
    "hidden/dataset_6": (dict(form="semimarkov", sd=.65, tau=2400), dict(form="logou", sd=.30, tau=2000)),
}
if __name__ == "__main__":
    for name, (c, d) in LEV.items():
        G.SPECS[name]["level"] = dict(common=c, idio=d)
        rec = G.run_one(name, HERE / "data" / f"{name.replace('/', '_')}_k9", 9)
        print(name, rec["n_trades"], round(rec["spectral_radius"], 3))
