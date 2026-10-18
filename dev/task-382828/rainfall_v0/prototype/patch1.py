import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

# ---- generator: synchronised storm-type changes (type = a run of fast runs)
p = "dev/task-382828/provenance/generate_data.py"
s = open(p, encoding="utf-8").read()
a = s.index("def coupled_factor"); b = s.index("def gpd(")
new = '''def coupled_factor(n, spec, rng):
    """storm-type regime + type-coupled fast factor.  The type can only change when a new fast run
    starts (a storm type is a run of fast runs): a visit of type j lasts a geometric number of fast
    runs with mean type_runs[j]; each fast run lasts MIN_RUN - 1 + geometric intervals with mean
    fast_dwell[j] and carries levels[j] + a value from that type's fast law.  Both factors therefore
    hold every value for at least MIN_RUN intervals.  Returns (log-scale contribution, type path)."""
    probs = np.asarray(spec["type_probs"], float)
    levels = np.asarray(spec["levels"], float)
    out = np.empty(n)
    types = np.empty(n, dtype=np.int64)
    t = 0
    j = int(rng.choice(len(levels), p=probs))
    runs_left = int(rng.geometric(1.0 / spec["type_runs"][j]))
    while t < n:
        if runs_left == 0:
            j = int(rng.choice(len(levels), p=probs))
            runs_left = int(rng.geometric(1.0 / spec["type_runs"][j]))
        d = spec["fast_dwell"][j]
        L = MIN_RUN - 1 + int(rng.geometric(1.0 / max(d - MIN_RUN + 1, 1.0001)))
        v = levels[j] + law(spec["fast_kind"][j], spec["fast_sd"][j], rng, 1)[0]
        out[t:t + L] = v
        types[t:t + L] = j
        t += L
        runs_left -= 1
    return out - out.mean(), types


'''
s = s[:a] + new + s[b:]
s = s.replace('''def storm(type_dwell, levels, fast_dwell, fast_sd, fast_kind, type_probs):
    return dict(type_dwell=type_dwell, levels=list(levels), fast_dwell=list(fast_dwell),''',
'''def storm(type_runs, levels, fast_dwell, fast_sd, fast_kind, type_probs):
    return dict(type_runs=list(type_runs), levels=list(levels), fast_dwell=list(fast_dwell),''')
s = s.replace("storm(130, [0.4, -0.4], [5, 25]", "storm([22, 6], [0.4, -0.4], [5, 25]")
s = s.replace("storm(160, [0.5, -0.33], [4.5, 30]", "storm([30, 5], [0.5, -0.33], [4.5, 30]")
s = s.replace("storm(100, [0.0, 0.0], [8, 8]", "storm([15, 15], [0.0, 0.0], [8, 8]")
s = s.replace("storm(120, [0.4, -0.4], [4.5, 25]", "storm([25, 6], [0.4, -0.4], [4.5, 25]")
s = s.replace("storm(150, [0.5, -0.33], [4, 30]", "storm([35, 5], [0.5, -0.33], [4, 30]")
s = s.replace("storm(140, [0.5, 0.0, -0.5], [4.5, 10, 40]", "storm([30, 14, 4], [0.5, 0.0, -0.5], [4.5, 10, 40]")
s = s.replace("storm(110, [-0.4, 0.4], [4.5, 25]", "storm([25, 5], [-0.4, 0.4], [4.5, 25]")
s = s.replace("storm(130, [0.3, -0.3], [4, 12]", "storm([30, 10], [0.3, -0.3], [4, 12]")
assert "storm(1" not in s, [l for l in s.splitlines() if "storm(1" in l]
s = s.replace("""      - a storm-type regime (slow runs; each type has its own level), and a fast within-storm factor
        whose law and run length depend on the type current at the start of the run (convective
        types: wide and fast; stratiform types: narrow and slow);""",
"""      - a storm-type regime (each type has its own level; the type changes only when a new fast run
        starts) and a fast within-storm factor whose law and run length depend on the current type
        (convective types: wide and fast; stratiform types: narrow and slow);""")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("generator updated")

# ---- reference: CoupledFast with synchronised type changes and type-specific values
p = "tasks/task-382828/solution/estimate.py"
s = open(p, encoding="utf-8").read()
a = s.index("class CoupledFast:"); b = s.index("# ============================================================================ model")
new = '''class CoupledFast:
    """storm-type regime synchronised with the fast factor.  States (type j, fast value k, phase p):
    phase p < m-1 -> p+1; at phase m-1 the fast value holds w.p. 1 - rF[j], otherwise a new run
    starts: the type stays (prob 1 - qT[j], new value from piF[j]) or is redrawn from piT (new type
    j2, value from piF[j2]).  Values vT[j] + vF[j][k] on type-specific KF-point grids.  Both factors
    hold every value for at least MIN_RUN intervals."""
    def __init__(self, KT=2, KF=4, m=MIN_RUN):
        self.KT, self.KF, self.m = KT, KF, m
        self.K = KT * KF * m
        self.nT = KT * (1 + KF) + (KT - 1)          # per type: logit rF, logit qT, etaF (KF-1); etaT
        self.nvT = KT - 1
        self.nvF = KT * (KF - 1)
        self.size = self.nT + self.nvT + self.nvF

    def init(self, fast_dwells, type_runs, type_levels, fast_vals, fast_eta=None):
        tp = []
        for j in range(self.KT):
            eta = [0.0] * (self.KF - 1) if fast_eta is None else list(fast_eta[j])
            tp += [_logit(1 / fast_dwells[j]), _logit(1 / type_runs[j])] + eta
        tp += [0.0] * (self.KT - 1)
        return np.concatenate([tp, list(type_levels), list(np.tile(fast_vals, self.KT))])

    def bounds(self):
        lo, hi = [], []
        for j in range(self.KT):
            lo += [-13.0, -13.0] + [-6.0] * (self.KF - 1)
            hi += [_logit(1 / 1.5), _logit(0.5)] + [6.0] * (self.KF - 1)
        lo += [-6.0] * (self.KT - 1)
        hi += [6.0] * (self.KT - 1)
        return (lo + [-4.0] * (self.nvT + self.nvF), hi + [4.0] * (self.nvT + self.nvF))

    def split(self, th):
        return th[:self.nT], th[self.nT:]

    def join(self, tp, vp):
        return np.concatenate([tp, vp])

    def values(self, vp):
        KT, KF = self.KT, self.KF
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        vF = vp[self.nvT:].reshape(KT, KF - 1)
        v = np.empty(KT * KF)
        for j in range(KT):
            v[j * KF] = vT[j]
            v[j * KF + 1:(j + 1) * KF] = vT[j] + vF[j]
        return np.repeat(v, self.m)

    def _parts(self, tp):
        KT, KF = self.KT, self.KF
        rF = np.empty(KT)
        qT = np.empty(KT)
        piF = np.empty((KT, KF))
        pos = 0
        for j in range(KT):
            rF[j] = _sig(tp[pos])
            qT[j] = _sig(tp[pos + 1])
            piF[j] = _softmax0(tp[pos + 2:pos + 1 + KF])
            pos += 1 + KF
        piT = _softmax0(tp[pos:pos + KT - 1])
        return rF, qT, piF, piT

    def trans(self, tp):
        KT, KF, m = self.KT, self.KF, self.m
        rF, qT, piF, piT = self._parts(tp)
        T = np.zeros((self.K, self.K))
        for j in range(KT):
            for k in range(KF):
                b = (j * KF + k) * m
                for p in range(m - 1):
                    T[b + p, b + p + 1] = 1.0
                last = b + m - 1
                T[last, last] += 1 - rF[j]
                for k2 in range(KF):
                    T[last, (j * KF + k2) * m] += rF[j] * (1 - qT[j]) * piF[j, k2]
                for j2 in range(KT):
                    for k2 in range(KF):
                        T[last, (j2 * KF + k2) * m] += rF[j] * qT[j] * piT[j2] * piF[j2, k2]
        wT = np.array([piT[j] / qT[j] * (m - 1 + 1 / rF[j]) for j in range(KT)])
        wT /= wT.sum()
        p0 = np.zeros(self.K)
        for j in range(KT):
            ph = _phase_law(rF[j], m)
            p0[j * KF * m:(j + 1) * KF * m] = wT[j] * (piF[j][:, None] * ph[None, :]).ravel()
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        KT, KF, m = self.KT, self.KF, self.m
        rF, qT, piF, piT = self._parts(tp)
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        vF = vp[self.nvT:].reshape(KT, KF - 1)
        wT = np.array([piT[j] / qT[j] * (m - 1 + 1 / rF[j]) for j in range(KT)])
        wT /= wT.sum()
        out = ["coupled", [round(float(w), 2) for w in wT]]
        for j in range(KT):
            vj = np.concatenate([[0.0], vF[j]])
            mu = (piF[j] * vj).sum()
            dwell = m - 1 + 1 / rF[j]
            out.append((round(float(vT[j] + mu), 2), round(dwell, 1), round(float(np.sqrt((piF[j] * (vj - mu) ** 2).sum())), 3),
                        round(dwell / qT[j], 0)))
        return tuple(out)


'''
s = s[:a] + new + s[b:]
old3 = """        cf = CoupledFast()
        th_c = cf.init(150.0, (fa, fb), [lev[1] - lev[0]], fvp, fast_eta=[ftp[1:], ftp[1:]])"""
new3 = """        cf = CoupledFast()
        th_c = cf.init((fa, fb), (25.0, 6.0), [lev[1] - lev[0]], fvp, fast_eta=[ftp[1:], ftp[1:]])"""
assert old3 in s
s = s.replace(old3, new3)
s = s.replace("""    storm-type-coupled factor (a 2-state type regime that carries its own level and selects the
    fast factor's run-length rate and law on a shared 4-point grid);""",
"""    storm-type-coupled factor (a 2-state type regime, changing only when a new fast run starts,
    that carries its own level and selects the fast factor's run-length rate, law and 4-point
    grid);""")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("reference updated")
