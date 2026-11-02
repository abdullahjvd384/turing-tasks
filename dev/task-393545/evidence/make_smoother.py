"""Write evidence/smoother_gpt.py: GPT-6's pooled-smoother estimator (dev/shared/smoother_core.py) with only the
input adapted to this task (spikes.csv / blocks.csv / artifacts.csv; the clock is in ms; the core's 600-unit kernel support replaced by
the stated 100 ms), the diagnostic grid set to the 120-s block (2000 bins of
60 ms), the stated filter family (v1.2: alpha function with latency d in [2, 4] ms and time constant tau in [1.5, 6] ms,
analytic derivatives), an upper bound 1.5 on the matrix entries (the core's 0.85 would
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
# kernel support set to the stated 100 ms
s = s.replace("600.", "100.")  # 600.' -> '100.


NEWK = """@njit
def kernel(s,c,g):
    if s<c or s>100.: return 0.
    x=(100.-c)/g; z=1.-np.exp(-x)*(1.+x); y=(s-c)/g
    return y*np.exp(-y)/(g*z)

@njit
def cumkernel(s,c,g):
    if s<=c: return 0.
    if s>=100.: return 1.
    x=(100.-c)/g; z=1.-np.exp(-x)*(1.+x); y=(s-c)/g
    return (1.-np.exp(-y)*(1.+y))/z

"""
NEWD = """@njit
def density_and_derivatives(s,c,g):
    if s<c or s>100.: return 0.,0.,0.
    x=(100.-c)/g; ex=np.exp(-x); z=1.-ex*(1.+x); y=(s-c)/g; ey=np.exp(-y)
    v=y*ey/(g*z)
    dz_dc=x*ex*(-1./g); dz_dg=x*ex*(-x/g)
    vc=(1.-y)*ey*(-1./g)/(g*z)-v*dz_dc/z
    vg=(1.-y)*ey*(-y/g)/(g*z)-v/g-v*dz_dg/z
    return v,vc,vg

@njit
def distribution_and_derivatives(s,c,g):
    if s<=c: return 0.,0.,0.
    if s>=100.: return 1.,0.,0.
    x=(100.-c)/g; ex=np.exp(-x); z=1.-ex*(1.+x); y=(s-c)/g; ey=np.exp(-y)
    F=(1.-ey*(1.+y))/z
    dz_dc=x*ex*(-1./g); dz_dg=x*ex*(-x/g)
    Fc=(y*ey/z)*(-1./g)-F*dz_dc/z
    Fg=(y*ey/z)*(-y/g)-F*dz_dg/z
    return F,Fc,Fg

"""
a = s.index("@njit\ndef kernel(s,c,g):"); b = s.index("@njit\ndef evaluate(")
s = s[:a] + NEWK + s[b:]
a = s.index("@njit\ndef density_and_derivatives(s,c,g):"); b = s.index("@njit\ndef objective_gradient(")
s = s[:a] + NEWD + s[b:]
s = s.replace("bounds=[(0.,1.5)]*9+[(1.,5.)]*3+[(1.,2.)]*3", "bounds=[(0.,1.5)]*9+[(2.,4.)]*3+[(1.5,6.)]*3")
s = s.replace("cc=np.full(3,2.5); gg=np.full(3,1.5)", "cc=np.full(3,3.0); gg=np.full(3,3.0)")
(Path(__file__).parent / "smoother_gpt.py").write_text(s, encoding="utf-8", newline="\n")
print("wrote smoother_gpt.py")
