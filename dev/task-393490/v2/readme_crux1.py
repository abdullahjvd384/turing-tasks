from pathlib import Path

R = Path(__file__).resolve().parents[3] / "tasks" / "task-393490" / "README.md"
s = R.read_text(encoding="utf-8")
i = s.index("1. **No one-dimensional model can be right, by construction.**")
j = s.index("2. **Extrapolation of measured rates fails (default attractor).**")
new = r'''1. **A one-dimensional model is wrong by construction.** A one-path diffusion sees only the potential of mean force
   of the extension, $ -\ln(e^{-G_1} + e^{-G_2}) $ inside the branch interval: the lower envelope of the two paths. Each
   path's transition state sits where the OTHER path is low, so the envelope has no barrier as high as either path's,
   and its kinetics, transition paths and force dependence cannot all match the data. A one-path model can bend the
   envelope's kinetics back towards the measured rates only by distorting $ D(x) $, and that compensation does not
   carry over to another force. Moreover, for any one-path diffusion $ \tau(f) $ is a Laplace transform of a positive
   measure in the force, so $ \ln \tau $ is convex in $ f $; the two-path kinetics are a sum of path rates with
   different force sensitivities, which a single convex curve cannot follow beyond the data. The method that solved
   the one-path version of this task (the exact one-path likelihood with nonparametric $ G $ and $ D(x) $, noise and
   coarse sampling handled exactly) is graded as the control `one_path`; its own simulations of a one-path model never
   show it the error.
'''
s = s[:i] + new + s[j:]
R.write_text(s, encoding="utf-8", newline="\n")
print("ok")
