"""v1.2.0 text fixes after the final consistency review (no data change): sparse-culture premise (no global bursts),
A as effective coupling, depression-recovery numbers against the cortical fits, citation scopes, README numbers
matched to facts.txt, stale task.toml / estimate.py / generate_data.py / make_smoother.py wording."""
from pathlib import Path

T = Path("tasks/task-393545")


def patch(path, R):
    p = T / path if not str(path).startswith("dev/") else Path(path)
    s = p.read_text(encoding="utf-8")
    for a, b in R:
        assert s.count(a) == 1, (str(p), a[:80], s.count(a))
        s = s.replace(a, b)
    p.write_text(s, encoding="utf-8", newline="\n")


patch("README.md", [
 ("depression model can get it right. The barrier is items 1, 2 and 4. The identifying fact is the 500-ms rule: 21-32 % of each neuron's\n   spikes carry",
  "depression model can get it right. The barrier is items 1, 2 and 4. The identifying fact is the 500-ms rule: on the hidden\n   files 21-32 % of each neuron's spikes carry"),
 ("(Markov jump\n   regimes of mean 0.45-1.1 s on four hidden files,",
  "(Markov jump\n   regimes of mean 0.45-0.9 s on four hidden files,"),
 ("**Physical premise.** Three spike-sorted neurons (single units) of a dissociated cortical culture on a\n"
  "multi-electrode array (20-kHz sampling), with coupling from absent to strong. Outside network bursts such cultures\n"
  "fire short cascades of a few spikes (Pasquale et al. 2008; Wagenaar, Pine and Potter 2006); the recorded blocks\n"
  "contain no network-wide bursts (cascades, runs of spikes of any neuron with gaps of at most 20 ms, hold 1.7-3.0\n"
  "spikes on average and at most 17). Recurrent excitation and\n"
  "short-term depression shape the cascades (Eytan and Marom 2006). Every generator effect against its real-world range:",
  "**Physical premise.** Three spike-sorted neurons (single units) of a very sparse dissociated cortical culture on a\n"
  "multi-electrode array (20-kHz sampling), with coupling from absent to strong. Denser cultures are dominated by\n"
  "globally synchronized network bursts; the very sparsest are not (Wagenaar, Pine and Potter 2006: \"Except for the\n"
  "very sparsest cultures, all cultures exhibited globally synchronized bursts\"), and outside network bursts cultures\n"
  "fire short cascades of a few spikes (Pasquale et al. 2008). The recorded blocks contain no network-wide bursts\n"
  "(cascades, runs of spikes of any neuron with gaps of at most 20 ms, hold 1.7-3.0 spikes on average and at most 17).\n"
  "Recurrent excitation and short-term depression shape the cascades (Eytan and Marom 2006). $ A $ is the effective\n"
  "coupling of a point-process model of the three recorded neurons (Truccolo et al. 2005; Pernice et al. 2011): the\n"
  "expected output of a spike through its direct synapses and through unrecorded neurons of the culture, not a\n"
  "single-synapse transmission probability. Every generator effect against its real-world range:"),
 ("| spike-transmission filter $ g_j $ | alpha function after a latency",
  "| spike-transmission filter $ g_j $ | alpha function (Rall 1967) after a latency"),
 ("Fetz and Gustafsson 1983; Barthó et al. 2004; Ito et al. 2014; Ostojic, Brunel and Hakim 2009 |",
  "Fetz and Gustafsson 1983; Barthó et al. 2004; Ito et al. 2014 (organotypic cultures); Ostojic, Brunel and Hakim 2009 |"),
 ("relative refractory period a few ms | Berry and Meister 1998 |",
  "relative refractory period a few ms | Berry and Meister 1998 (retina) |"),
 ("| 0-0.75 expected spikes per presynaptic spike at rest; reduced in activity by depression | strong functional connections between units of mature cultures, which sustain repeated cascades | Eytan and Marom 2006; Ito et al. 2014 |",
  "| 0-0.75 expected spikes per presynaptic spike at rest (effective coupling); reduced in activity by depression | monosynaptic spike transmission between single pairs typically a few percent per presynaptic spike in vivo; effective coupling adds drive relayed through unrecorded neurons; sparse cultures form stronger connections between recorded pairs than dense ones (hippocampal cultures); cultures sustain repeated cascades | Barthó et al. 2004; English et al. 2017; Pernice et al. 2011; Ivenshitz and Segal 2010; Biffi et al. 2013; Eytan and Marom 2006 |"),
 ("self-evoked intervals with median 4.5-14 ms; own-spike intervals", "filter median delay 4.5-14 ms; own-spike intervals"),
 ("intrinsically bursting and chattering cortical cells fire 2-5 spikes at 150-300 Hz after an afterdepolarisation; autapses are common in cultured neurons",
  "intrinsically bursting cortical cells fire 2-5 spikes at 150-300 Hz after an afterdepolarisation, chattering cells at 350-700 Hz; autapses are common in cultured neurons"),
 ("0.25-0.78 activity-weighted |", "0.26-0.78 activity-weighted |"),
 ("(half of the deficit within 100-240 ms for the gradual forms); release fraction 0.3-0.6 per spike | utilisation 0.2-0.7; recovery from depression with a fast component of a few hundred ms and slower components of seconds | Tsodyks and Markram 1997; Varela et al. 1997; Abbott et al. 1997; Zucker and Regehr 2002 |",
  "(half of the deficit within 110-240 ms for the gradual forms); release fraction 0.3-0.6 per spike | utilisation 0.2-0.7; exponential recovery with a time constant of about 0.4-0.8 s for the fast component (half-time about 0.26-0.55 s) and slower components of seconds; recovery accelerates with activity through calcium-dependent replenishment | Tsodyks and Markram 1997; Varela et al. 1997; Abbott et al. 1997; Dittman and Regehr 1998; Wang and Kaczmarek 1998; Zucker and Regehr 2002 |"),
 ("| artifact gaps | 0.5-3 s, 5-10 % of the recording time,", "| artifact gaps | 0.5-3 s, 5.0-10.1 % of the recording time,"),
 ("refractory recovery with no after-hyperpolarisation beyond 5 ms; recovery from depression complete within 500 ms\n"
  "(slow components of seconds omitted);",
  "refractory recovery with no after-hyperpolarisation beyond 5 ms; recovery from depression complete within 500 ms,\n"
  "which the stated 500-ms rule needs: the generated half-recovery (110-240 ms) is 1.1 to 5 times faster than the\n"
  "cited cortical fits of the fast component, and slow components of seconds are omitted; drive relayed through\n"
  "unrecorded neurons shares the presynaptic neuron's filter (a relay adds a few ms, within the generated half-widths);"),
 ("Artifacts: 0.5-3 s, 5-10 % of the recording time,", "Artifacts: 0.5-3 s, 5.0-10.1 % of the recording time,"),
 ("self-coupling at its 0.8 bound,", "self-coupling 0.8 (above every graded set),"),
 ("lift the spectral radius by about 0.03 (measured on a v1.0\nedge set: +0.056 without the rule, +0.023 with it).",
  "lift the spectral radius by about 0.03 (measured during\ndevelopment)."),
 ("Further: Hawkes, A. G. (1971).",
  "English, D. F., McKenzie, S., Evans, T., Kim, K., Yoon, E. and Buzsáki, G. (2017). Pyramidal cell-interneuron\n"
  "circuit architecture and dynamics in hippocampal networks. Neuron 96(2), 505-520. Ivenshitz, M. and Segal, M.\n"
  "(2010). Neuronal density determines network connectivity and spontaneous activity in cultured hippocampus. Journal\n"
  "of Neurophysiology 104(2), 1052-1060. Biffi, E., Regalia, G., Menegon, A., Ferrigno, G. and Pedrocchi, A. (2013).\n"
  "The influence of neuronal density and maturation on network activity of hippocampal cell cultures: a methodological\n"
  "study. PLoS ONE 8(12), e83899. Dittman, J. S. and Regehr, W. G. (1998). Calcium dependence and recovery kinetics of\n"
  "presynaptic depression at the climbing fiber to Purkinje cell synapse. Journal of Neuroscience 18(16), 6147-6162.\n"
  "Wang, L.-Y. and Kaczmarek, L. K. (1998). High-frequency firing helps replenish the readily releasable pool of\n"
  "synaptic vesicles. Nature 394(6691), 384-388. Further: Hawkes, A. G. (1971)."),
])

patch("task.toml", [
 ("modelled as a Hawkes process with heavy-tailed response delays whose evoked output is scaled by short-term synaptic depression of unstated form and whose background carries a randomly varying network-state level of unstated form,",
  "modelled as a Hawkes process with an alpha-function transmission filter after a 2-4 ms latency and refractoriness, whose evoked output is scaled by short-term synaptic depression of unstated form and whose background carries a randomly varying per-neuron excitability level of unstated form,"),
 ("with a latent network-state level and unrecorded spikes", "with a latent per-neuron excitability level, refractoriness and unrecorded spikes"),
])

patch("solution/estimate.py", [
 ("    25-50 % too low,", "    19-50 % too low,"),
 ("times a network-state LEVEL L_i(t)", "times an excitability LEVEL L_i(t)"),
 ("a 2-parameter maximisation per presynaptic neuron for\n(d_j, tau_j) from a weighted lag histogram;",
  "a 2-parameter maximisation per presynaptic neuron for\n(d_j, tau_j) of the observed-data likelihood, refractory loss included (every iteration up to 15, then every 5th);"),
 ("their recovery windows are ignored), the\nkernel-shape step ignores the refractory loss, the efficacy within a history class is one value,",
  "their recovery windows are ignored), the\nefficacy within a history class is one value,"),
 ('''@njit(cache=False)
def kernel_obj(x, hist, lagmean, Tj, j_sel, c, ca, cb, cn, effl):
    """Negative profile objective for presynaptic neuron j (A[:, j] profiled out):
       sum_b hist_b log g(lagmean_b; c, gamma) - T_j log sum_l e_l M_l(c, gamma)."""
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for b in range(hist.shape[0]):
        if hist[b] > 0:
            v += hist[b] * np.log(max(gdens(lagmean[b], cc, gg), 1e-300))
    M = 0.0
    for l in range(c.shape[0]):
        if c[l] == j_sel:
            mm = 0.0
            for w in range(cn[l]):
                mm += gcdf(cb[l, w], cc, gg) - gcdf(ca[l, w], cc, gg)
            M += effl[l] * mm
    return -(v - Tj * np.log(M))


''', ""),
])

patch("tests/generate_data.py", [
 ("self-coupling A[i, i] <= 0.8 (autapses", "self-coupling A[i, i] <= 0.75 (autapses"),
 ("times a network-state\n      LEVEL L_i(t)", "times an excitability\n      LEVEL L_i(t)"),
 ("# A: resting coupling (efficacy 1); c, g: Lomax scale (ms) and tail exponent per presynaptic neuron;",
  "# A: resting coupling (efficacy 1); lat, tau: filter latency and time constant (ms) per presynaptic neuron;"),
])

for mk in ("solution/evidence/make_smoother.py", "dev/task-393545/evidence/make_smoother.py"):
    patch(mk, [("# v1.1.0: kernel support 100 ms (the core hard-codes 600.)", "# kernel support set to the stated 100 ms")])
print("v12c text fixes applied")
