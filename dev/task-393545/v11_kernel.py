"""v1.1.0 (AR 2026-11-01, Scientific validity check 10 'physical premise' FAIL): replace the order-flow kernel scale
(power law to 600 ms, c 1-10 ms, gamma 0.4-0.9, which put up to ~24 % of a monosynaptic response beyond 100 ms) by a
physical monosynaptic one: truncated Lomax on [0, 100] ms, c in [1, 5] ms, gamma in [1, 2] (>= 95 % of the response
within 50 ms). Per-neuron values are mapped from the v1 specs by c' = min(5, 0.5 + c / 2), gamma' = 1 + 2 (gamma - 0.4)
(same ordering and spread; every other spec value unchanged). Applies the change to the generator, the reference,
the variants script, the smoother builder and the edge specs."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def cmap(c):
    return round(min(5.0, 0.5 + c / 2.0), 2)


def gmap(g):
    return round(1.0 + 2.0 * (g - 0.4), 2)


def remap_specs(s):
    def rc(m):
        vals = [float(x) for x in m.group(1).split(",")]
        return "c=[" + ", ".join(f"{cmap(v):g}" for v in vals) + "]"

    def rg(m):
        vals = [float(x) for x in m.group(1).split(",")]
        return "g=[" + ", ".join(f"{gmap(v):g}" for v in vals) + "]"
    s = re.sub(r"\bc=\[([0-9., ]+)\]", rc, s)
    s = re.sub(r"\bg=\[([0-9., ]+)\]", rg, s)
    return s


# generator
p = ROOT / "tasks/task-393545/tests/generate_data.py"
s = p.read_text(encoding="utf-8")
assert "L_CUT = 600.0" in s
s = s.replace("L_CUT = 600.0", "L_CUT = 100.0")
s = s.replace("g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)) on 0 <= s <= 600 ms.",
              "g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)) on 0 <= s <= 100 ms, c_j in [1, 5] ms,\n"
              "      gamma_j in [1, 2]: a monosynaptic spike-transmission filter that peaks within milliseconds and decays over\n"
              "      tens of milliseconds (membrane time constant), at least 95 % of its mass within 50 ms.")
s = s.replace('"truncated Lomax on [0, 600] ms"', '"truncated Lomax on [0, 100] ms"')
s = remap_specs(s)
p.write_text(s, encoding="utf-8", newline="\n")

# reference and variants
for rel in ("tasks/task-393545/solution/estimate.py", "dev/task-393545/evidence/variants.py"):
    p = ROOT / rel
    s = p.read_text(encoding="utf-8")
    assert "L_CUT = 600.0" in s, rel
    s = s.replace("L_CUT = 600.0", "L_CUT = 100.0")
    s = s.replace("truncated Lomax (power law) on [0, 600] ms", "truncated Lomax (power law) on [0, 100] ms")
    p.write_text(s, encoding="utf-8", newline="\n")

# smoother builder: kernel support 100 ms and the stated bounds
p = ROOT / "dev/task-393545/evidence/make_smoother.py"
s = p.read_text(encoding="utf-8")
if "600.' -> '100." not in s:
    s = s.replace('for a, b in rep:\n    assert a in s, a[:60]\n    s = s.replace(a, b)',
                  'for a, b in rep:\n    assert a in s, a[:60]\n    s = s.replace(a, b)\n'
                  '# v1.1.0: kernel support 100 ms (the core hard-codes 600.)\n'
                  's = s.replace("600.", "100.")  # 600.\' -> \'100.\n')
    s = s.replace('"bounds=[(0.,1.5)]*9+[(1.,10.)]*3+[(.4,.9)]*3"', '"bounds=[(0.,1.5)]*9+[(1.,5.)]*3+[(1.,2.)]*3"')
    s = s.replace('"cc=np.full(3,4.0); gg=np.full(3,.65)"', '"cc=np.full(3,2.5); gg=np.full(3,1.5)"')
    s = s.replace("(spikes.csv / blocks.csv / artifacts.csv; the clock is in ms and the kernel support is\n600 ms, so the core's 600-unit support applies unchanged)",
                  "(spikes.csv / blocks.csv / artifacts.csv; the clock is in ms; the core's 600-unit kernel support replaced by\nthe stated 100 ms)")
    s = s.replace("the stated kernel-scale bounds [1, 10] ms", "the stated kernel bounds c in [1, 5] ms and gamma in [1, 2]")
p.write_text(s, encoding="utf-8", newline="\n")

# edge specs: kernel at the new bounds
p = ROOT / "dev/task-393545/evidence/edge_specs.py"
s = p.read_text(encoding="utf-8")
s = s.replace("c=[1, 10, 1], g=[.4, .9, .9]", "c=[1, 5, 1], g=[1, 2, 2]").replace("c=[10, 1, 5], g=[.9, .4, .6]", "c=[5, 1, 3], g=[2, 1, 1.4]")
s = s.replace("kernel scales at both bounds (c = 1, 10, 1) and gamma at both bounds (0.4, 0.9, 0.9)",
              "kernel scales at both bounds (c = 1, 5, 1) and gamma at both bounds (1, 2, 2)")
s = s.replace("c = (10, 1, 5), gamma = (0.9, 0.4, 0.6)", "c = (5, 1, 3), gamma = (2, 1, 1.4)")
p.write_text(s, encoding="utf-8", newline="\n")
print("v1.1 kernel applied")
