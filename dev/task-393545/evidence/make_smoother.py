"""Write evidence/smoother_gpt.py: GPT-6's pooled-smoother estimator (dev/shared/smoother_core.py) with only the
input adapted to this task (spikes.csv / blocks.csv / artifacts.csv; the clock is in ms; the core's 600-unit kernel support replaced by
the stated 100 ms), the diagnostic grid set to the 120-s block (2000 bins of
60 ms), the stated kernel bounds c in [1, 5] ms and gamma in [1, 2], an upper bound 1.5 on the matrix entries (the core's 0.85 would
cap supercritical sets), the output keys renamed, and an optional --smooth / --prior (fixed smoothing width in
120-ms bins and ridge prior instead of the diagnostic's choice)."""
from pathlib import Path

root = Path(__file__).resolve().parents[3]
s = (root / "dev" / "shared" / "smoother_core.py").read_text(encoding="utf-8")
head = '''"""GPT-6's pooled-smoother estimator (dev/shared/smoother_core.py), input adapted for #393545 (see
dev/task-393545/evidence/make_smoother.py). Negative control (smoother_*): a linear Hawkes fit with a smoothed
shared level, no synaptic depression.
"""
'''
s = head + s[s.index("import argparse"):]
rep = [
    ("bounds=[(0.,.85)]*9+[(3.,30.)]*3+[(.4,.9)]*3", "bounds=[(0.,1.5)]*9+[(1.,5.)]*3+[(1.,2.)]*3"),
    ("cc=np.full(3,12.0); gg=np.full(3,.65)", "cc=np.full(3,2.5); gg=np.full(3,1.5)"),
    ("    nb=390; B=60.\n", "    nb=2000; B=60.\n"),
    ("days=pd.read_csv(datadir+'/nights.csv').rename(columns={'start':'open','end':'close'}); outs=pd.read_csv(datadir+'/outages.csv'); contacts=pd.read_csv(datadir+'/errors.csv')",
     "days=pd.read_csv(datadir+'/blocks.csv').rename(columns={'start':'open','end':'close'}); outs=pd.read_csv(datadir+'/artifacts.csv'); contacts=pd.read_csv(datadir+'/spikes.csv').rename(columns={'neuron':'type'})"),
    ("def run(datadir, override=False):", "def run(datadir, override=False, fixed=None):"),
    ("    if override:\n        prior=2.; smooth=3.\n", "    if override:\n        prior=2.; smooth=3.\n    if fixed is not None:\n        smooth, prior = fixed\n"),
    ("    return {'branching_matrix':A.tolist(),'endogenous_fraction':fraction}, prior",
     "    return {'coupling_matrix':A.tolist(),'evoked_fraction':fraction}, prior"),
    ("    parser=argparse.ArgumentParser(); parser.add_argument('--data-dir',required=True); parser.add_argument('--output',required=True)\n    args=parser.parse_args()\n    answer,prior=run(args.data_dir)\n    if prior<1.5:",
     "    parser=argparse.ArgumentParser(); parser.add_argument('--data-dir',required=True); parser.add_argument('--output',required=True)\n    parser.add_argument('--smooth',type=float); parser.add_argument('--prior',type=float,default=2.)\n    args=parser.parse_args()\n    fixed=None if args.smooth is None else (args.smooth,args.prior)\n    answer,prior=run(args.data_dir,fixed=fixed)\n    if fixed is None and prior<1.5:"),
    ("        for key in ('branching_matrix','endogenous_fraction'):", "        for key in ('coupling_matrix','evoked_fraction'):"),
]
for a, b in rep:
    assert a in s, a[:60]
    s = s.replace(a, b)
# v1.1.0: kernel support 100 ms (the core hard-codes 600.)
s = s.replace("600.", "100.")  # 600.' -> '100.

(Path(__file__).parent / "smoother_gpt.py").write_text(s, encoding="utf-8", newline="\n")
print("wrote smoother_gpt.py")
