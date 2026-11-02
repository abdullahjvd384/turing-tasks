"""v1.2.0 (second Task Data Validation AR, 2026-11-02, Scientific validity check 10 physical premise FAIL): the v1.1
transmission filter (truncated power law starting at zero lag; ~75 % of the mass within 1 ms at c = 1 ms, gamma = 2)
put evoked spikes before chemical-synaptic latency and, for self-coupling, inside the refractory period.

Changes to tests/generate_data.py:
  * transmission filter = alpha function with latency (Rall 1967): g_j(s) = (s - d_j) / tau_j^2 exp(-(s - d_j)/tau_j)
    for d_j <= s <= 100 ms (normalised), zero before the latency d_j in [2, 4] ms; time to peak after onset
    tau_j in [1.5, 6] ms; per neuron d' = 2 + (c - 1) / 2, tau' = 1.5 + 4.5 (gamma - 1) from the v1.1 values;
  * absolute refractory period REFR = 2 ms for every neuron: the intensity of neuron i is zero for 2 ms after each of
    its own spikes (exact thinning: a spike popped within 2 ms of the neuron's previous spike does not occur; it is
    not recorded, does not deplete and evokes nothing). d_min = REFR, so no self-evoked mass falls into the
    neuron's own refractory window;
  * recorded times on a 20-kHz sampling grid (multiples of 0.05 ms), files written with two decimals.
Every other spec value and every seed unchanged."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
p = ROOT / "tasks/task-393545/tests/generate_data.py"
s = p.read_text(encoding="utf-8")


def dmap(c):
    return round(2.0 + (c - 1.0) / 2.0, 3)


def tmap(g):
    return round(1.5 + 4.5 * (g - 1.0), 3)


def rc(m):
    vals = [float(x) for x in m.group(1).split(",")]
    return "lat=[" + ", ".join(f"{dmap(v):g}" for v in vals) + "]"


def rg(m):
    vals = [float(x) for x in m.group(1).split(",")]
    return "tau=[" + ", ".join(f"{tmap(v):g}" for v in vals) + "]"


s = re.sub(r"\bc=\[([0-9., ]+)\]", rc, s)
s = re.sub(r"\bg=\[([0-9., ]+)\]", rg, s)

old_doc = s[s.index("  * g_j: response-delay density"):s.index("  * e_k: synaptic efficacy")]
new_doc = ("  * g_j: spike-transmission filter of neuron j's spikes, an alpha function with latency (Rall 1967):\n"
           "      g_j(s) proportional to (s - d_j) exp(-(s - d_j) / tau_j) for d_j <= s <= 100 ms, zero otherwise, with the\n"
           "      latency d_j in [2, 4] ms and the time to peak after onset tau_j in [1.5, 6] ms (peak 3.5-10 ms after the\n"
           "      presynaptic spike, more than 99 % of the mass within 50 ms).\n"
           "  * absolute refractory period: the intensity of neuron i is zero for REFR = 2 ms after each of its own spikes\n"
           "      (exact thinning: a spike falling within 2 ms of the neuron's previous spike does not occur, is not\n"
           "      recorded, does not change the efficacy and evokes nothing). A[i, j] is the integral of the contribution\n"
           "      A[i, j] e g_j, i.e. the expected number evoked in the absence of refractory losses.\n")
s = s.replace(old_doc, new_doc)
s = s.replace("L_CUT = 100.0", "L_CUT = 100.0\nREFR = 2.0          # absolute refractory period (ms)\nGRID = 0.05         # sampling interval of the recorded times (ms; 20 kHz)")
old_k = s[s.index("def lomax_delays(rng, c, g, n):"):s.index("def shape(")]
new_k = ('def alpha_delays(rng, d, tau, n):\n'
         '    """n draws from the alpha-function filter with latency d: d + Gamma(2, tau), truncated at L_CUT."""\n'
         '    out = np.empty(0)\n'
         '    while out.size < n:\n'
         '        x = d + rng.gamma(2.0, tau, n)\n'
         '        out = np.concatenate([out, x[x <= L_CUT]])\n'
         '    return out[:n]\n\n\n')
s = s.replace(old_k, new_k)
old_loop = s[s.index("    eff = {}\n    times, types, trig, effs = [], [], [], []\n    while heap:"):s.index("        if len(times) > 2_000_000:")]
new_loop = ('    eff = {}\n    last = {}\n    times, types, trig, effs = [], [], [], []\n    n_refractory = 0\n    while heap:\n'
            '        t, j, tr = heapq.heappop(heap)\n'
            '        if t - last.get(j, -1e18) < REFR:      # absolute refractory period: this spike does not occur\n'
            '            n_refractory += 1\n'
            '            continue\n'
            '        last[j] = t\n'
            '        b = int(t // STRIDE)\n'
            '        if (b, j) not in eff:\n'
            '            eff[b, j] = Efficacy(spec["form"], spec["dep"][j])\n'
            '        e = eff[b, j].at_spike(t)\n'
            '        times.append(t); types.append(j); trig.append(tr); effs.append(e)\n'
            '        close = b * STRIDE + BLOCK\n'
            '        for i in range(D):\n'
            '            nc = rng.poisson(A[i, j] * e)\n'
            '            if nc:\n'
            '                for dl in alpha_delays(rng, spec["lat"][j], spec["tau"][j], nc):\n'
            '                    tc = t + float(dl)\n'
            '                    if tc < close:\n'
            '                        heapq.heappush(heap, (tc, i, 1))\n')
s = s.replace(old_loop, new_loop)
s = s.replace("    times = np.round(np.asarray(times), 3); types = np.asarray(types); trig = np.asarray(trig, bool)",
              "    times = np.round(np.asarray(times) / GRID) * GRID; types = np.asarray(types); trig = np.asarray(trig, bool)")
s = s.replace('    return dict(times=times[rec], types=types[rec], trig=trig[rec], effs=effs, types_all=types, rec=rec,\n'
              '                artifacts=arts, n_total=int(len(times)), n_unrecorded=int((~rec).sum()))',
              '    return dict(times=times[rec], types=types[rec], trig=trig[rec], effs=effs, types_all=types, rec=rec,\n'
              '                artifacts=arts, n_total=int(len(times)), n_unrecorded=int((~rec).sum()), n_refractory=n_refractory)')
s = s.replace('"kernel": {"family": "truncated Lomax on [0, 100] ms", "c_ms": spec["c"], "gamma": spec["g"]},',
              '"kernel": {"family": "alpha function with latency on [d, 100] ms", "latency_ms": spec["lat"], "tau_ms": spec["tau"]},\n'
              '        "refractory_ms": REFR, "n_refractory_losses": sim["n_refractory"], "time_grid_ms": GRID,')
s = s.replace('            fh.write(f"{t:.3f},{c}\\n")', '            fh.write(f"{t:.2f},{c}\\n")')
for need in ("alpha_delays(rng, spec[\"lat\"]", "REFR = 2.0", "n_refractory=n_refractory", 'f"{t:.2f},{c}', "lat=[", "tau=["):
    assert need in s, need
assert "lomax" not in s and "c=[" not in s
p.write_text(s, encoding="utf-8", newline="\n")
print("generator v1.2 written")
