"""Stage the v1.1.0 calibration datasets under cal/data (k0 = the shipped file, k1..k3 fresh realisations seed + 1000 k;
dev_1..3 = the development files; edges via solution/evidence/edge_specs.py). usage: python stage_cal.py"""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / "tasks" / "task-392762"
sys.path.insert(0, str(TASK / "solution" / "evidence"))
import edge_specs as E  # noqa: E402

G = E.G


def one(args):
    name, out, k = args
    G.run_one(name, HERE / "cal" / "data" / out, k)
    return out


if __name__ == "__main__":
    jobs = [(f"hidden/dataset_{h}", f"hidden_{h}_k{k}", k) for h in range(1, 7) for k in range(4)]
    jobs += [(f"dev/dataset_{d}", f"dev_{d}", 0) for d in (1, 2, 3)]
    jobs += [(f"edge/edge_{e}", f"edge_{e}_k{k}", k) for e in (1, 2, 3) for k in (0, 1)]
    with ProcessPoolExecutor(8) as ex:
        for o in ex.map(one, jobs):
            print(o, flush=True)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for h in range(1, 7):
        assert sha(HERE / f"cal/data/hidden_{h}_k0/trades.csv") == sha(TASK / f"tests/data/hidden_{h}/hidden_trades.csv")
    for d in (1, 2, 3):
        assert sha(HERE / f"cal/data/dev_{d}/trades.csv") == sha(TASK / f"environment/data/dataset_{d}/trades.csv")
    print("k0 and dev staged byte-identical to the shipped files")
