"""v1.2.0: give GPT-6's smoother control (make_smoother.py -> smoother_gpt.py) the stated transmission-filter family
(alpha function with latency d in [2, 4] ms and time constant tau in [1.5, 6] ms, support to 100 ms), with analytic
derivatives, so that it fails for omitting depression and not for a wrong kernel family."""
from pathlib import Path

p = Path(__file__).resolve().parent / "evidence" / "make_smoother.py"
s = p.read_text(encoding="utf-8")
KER = r'''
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
'''
anchor = "(Path(__file__).parent / \"smoother_gpt.py\").write_text(s, encoding=\"utf-8\", newline=\"\\n\")"
assert anchor in s and "NEWK =" not in s
s = s.replace(anchor, KER + anchor)
s = s.replace("the stated kernel bounds c in [1, 5] ms and gamma in [1, 2]",
              "the stated filter family (v1.2: alpha function with latency d in [2, 4] ms and time constant tau in [1.5, 6] ms,\nanalytic derivatives)")
p.write_text(s, encoding="utf-8", newline="\n")
print("make_smoother updated")
