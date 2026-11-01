"""Patch est.py: TM M-step as a profile over A[:, j] (A_ij = T_ij / sum e m), bounded, grid start."""
s = open("est.py", encoding="utf-8").read()
a_ = s.index("                def negq(x, j=j, sel=sel):")
old = s[a_:s.index("            effl = tm_eff(t, c, tmU, tmT)\n", a_)]
assert old
new = '''                Tj = T[:, j].sum()
                def negq(x, j=j, sel=sel, Tj=Tj):
                    Uj = min(max(x[0], 0.0), 0.95); tj = min(max(x[1], 5.0), 3000.0)
                    UU = tmU.copy(); TT = tmT.copy(); UU[j] = Uj; TT[j] = tj
                    ee = tm_eff(t, c, UU, TT)[sel]
                    return -(np.sum(wl[sel] * np.log(np.maximum(ee, 1e-12))) - Tj * np.log(np.sum(ee * ml[sel])))
                if it < 3:
                    grid = [(u, tt) for u in (0.1, 0.3, 0.5, 0.7) for tt in (50.0, 150.0, 400.0, 1000.0)]
                    x0 = min(grid, key=negq)
                else:
                    x0 = (tmU[j], tmT[j])
                res = minimize(negq, np.array(x0), method="Nelder-Mead",
                               options={"maxiter": 80, "xatol": 1e-3, "fatol": 1e-3})
                tmU[j] = min(max(res.x[0], 0.0), 0.95); tmT[j] = min(max(res.x[1], 5.0), 3000.0)
'''
s = s.replace(old, new)
open("est.py", "w", encoding="utf-8", newline="\n").write(s)
print("ok")
