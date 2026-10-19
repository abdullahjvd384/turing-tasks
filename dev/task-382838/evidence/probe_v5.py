"""v5 design probe: reference vs the window / route traps on one replicate of each hidden spec.
usage: python probe_v5.py <seed> <method> [...]"""
import sys, tempfile
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance")); sys.path.insert(0, str(HERE))
import generate_data as G


def one(job):
    name, seed, method = job
    import importlib.util
    if 'oracle_core' not in sys.modules:
        sp = importlib.util.spec_from_file_location('oracle_core', HERE.parents[2] / 'tasks/task-382838/solution/estimate.py')
        m = importlib.util.module_from_spec(sp); sys.modules['oracle_core'] = m; sp.loader.exec_module(m)
    import controls as C
    s = G.SPECS[name]; t = G.truth(s)
    with tempfile.TemporaryDirectory() as td:
        G.write_dataset(Path(td), s, seed)
        med, q = C._reference(td) if method == "oracle" else C.METHODS[method](td)
    return f"{name} {method:14s} median {med - t['median']:+.3f} q95 {q - t['q95']:+.3f}"


if __name__ == "__main__":
    seed, methods = int(sys.argv[1]), sys.argv[2:]
    jobs = [(n, seed, m) for n in G.SPECS if n.startswith("hidden_") for m in methods]
    with Pool(3) as pool:
        for line in pool.imap(one, jobs):
            print(line, flush=True)
