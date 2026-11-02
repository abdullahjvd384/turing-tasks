r"""v1.2.0 text fixes after the final strict premise review (no data change): story vs data (no network bursts;
spike-sorted single neurons, coupling absent to strong), the background level re-described as a per-neuron slowly
varying excitability (gain) level (independent per neuron, as generated), depression recovery numbers and citations,
radius row over all nine sets, self-evoked interval timing, avalanche citation (dissociated cultures), wording."""
from pathlib import Path

p = Path("tasks/task-393545/README.md"); s = p.read_text(encoding="utf-8")
R = [
 ("their own spikes, and the background carries a randomly varying network-state level of unstated form.",
  "their own spikes, and the background carries a randomly varying excitability level of unstated form."),
 ("4. **Hidden persistent network-state level.** The background varies with a level of unstated form",
  "4. **Hidden persistent excitability level.** The background varies with a per-neuron level of unstated form"),
 ("**Physical premise.** Three strongly coupled units of a dissociated cortical culture on a multi-electrode array\n"
  "(20-kHz sampling). Such networks fire short burst cascades (neuronal avalanches) between and within network bursts;\n"
  "recurrent excitation is strong and short-term depression limits the cascades (Beggs and Plenz 2003; Wagenaar, Pine\n"
  "and Potter 2006; Eytan and Marom 2006). Every generator effect against its real-world range:",
  "**Physical premise.** Three spike-sorted neurons (single units) of a dissociated cortical culture on a\n"
  "multi-electrode array (20-kHz sampling), with coupling from absent to strong. Outside network bursts such cultures\n"
  "fire short cascades of a few spikes (Pasquale et al. 2008; Wagenaar, Pine and Potter 2006); the recorded blocks\n"
  "contain no network-wide bursts (cascades of 1.5-2.8 spikes on average, up to 17). Recurrent excitation and\n"
  "short-term depression shape the cascades (Eytan and Marom 2006). Every generator effect against its real-world range:"),
 ("| monosynaptic latency 1-4 ms (chemical synapse plus axonal conduction); spike-transmission delays in cortical cultures a few to about 15 ms; cross-correlogram peaks a few ms wide on a broader EPSP-time-course base | Fetz and Gustafsson 1983; Barthó et al. 2004; Ito et al. 2014; Ostojic, Brunel and Hakim 2009 |",
  "| monosynaptic latency 1-4 ms (chemical synapse plus axonal conduction); functional transmission delays in cortical cultures a few to about 10 ms; EPSP-shaped spike transmission in the high-noise regime | Fetz and Gustafsson 1983; Barthó et al. 2004; Ito et al. 2014; Ostojic, Brunel and Hakim 2009 |"),
 ("| self-coupling $ A[i][i] $ | 0.20-0.75 (0.80 on a class-edge stress set); own-spike intervals: 4-9 % below 5 ms, 17-31 % below 10 ms |",
  "| self-coupling $ A[i][i] $ | 0.20-0.75 (0.80 on a class-edge stress set); self-evoked intervals with median 4.5-14 ms; own-spike intervals: 4-9 % below 5 ms, 17-31 % below 10 ms |"),
 ("| resting radius | 0.62-1.25 at efficacy 1; 0.45-0.78 activity-weighted |",
  "| resting radius | 0.45-1.25 at efficacy 1 (0.62-1.25 on the hidden sets); 0.25-0.78 activity-weighted |"),
 ("| depression | mean efficacy at the spikes 0.50-0.81, full recovery within 500 ms; release fraction 0.3-0.6 per spike | utilisation 0.2-0.7 and recovery over hundreds of ms in cortical synapses | Tsodyks and Markram 1997; Abbott et al. 1997; Zucker and Regehr 2002 |",
  "| depression | mean efficacy at the spikes 0.50-0.81; recovery complete within 200-480 ms of silence (half of the deficit within 100-240 ms for the gradual forms); release fraction 0.3-0.6 per spike | utilisation 0.2-0.7; recovery from depression with a fast component of a few hundred ms and slower components of seconds | Tsodyks and Markram 1997; Varela et al. 1997; Abbott et al. 1997; Zucker and Regehr 2002 |"),
 ("| network-state level | regimes of mean 0.45-1.1 s, or log-OU with correlation time 1.2-1.5 s; log-sd 0.55-0.7 | up / down and network states lasting 0.2-2 s | Sanchez-Vives and McCormick 2000 |",
  "| excitability level (per neuron) | regimes of mean 0.45-1.1 s, or log-OU with correlation time 1.2-1.5 s; log-sd 0.55-0.7, standard deviation at most 0.80 times the mean | intermittent fluctuations of single cultured cortical neurons' excitability over seconds and longer | Gal et al. 2010 |"),
 ("| artifact gaps | 0.5-3 s, 5-10 % of the recording time, at least 1 s from block edges, independent of the spikes | blanking of stimulation and motion artifacts | |",
  "| artifact gaps | 0.5-3 s, 5-10 % of the recording time, at least 1 s from block edges, independent of the spikes | blanking of stimulation artifacts and electrical-noise or baseline excursions | |"),
 ("refractory recovery with no after-hyperpolarisation beyond 5 ms; independent levels per unit; a complete record\noutside artifacts.",
  "refractory recovery with no after-hyperpolarisation beyond 5 ms; recovery from depression complete within 500 ms\n(slow components of seconds omitted); excitability levels independent per neuron (in cultures part of the slow\nexcitability fluctuation is shared); a complete record outside artifacts."),
]
for a, b in R:
    assert a in s, a[:90]
    s = s.replace(a, b)
refs_old = "Further: Hawkes, A. G. (1971)."
assert refs_old in s
extra = ("Barthó, P., Hirase, H., Monconduit, L., Zugaro, M., Harris, K. D. and Buzsáki, G. (2004). Characterization of\n"
         "neocortical principal cells and interneurons by network interactions and extracellular features. Journal of\n"
         "Neurophysiology 92(1), 600-608. Berry, M. J. and Meister, M. (1998). Refractoriness and neural precision. Journal of\n"
         "Neuroscience 18(6), 2200-2211. Connors, B. W. and Gutnick, M. J. (1990). Intrinsic firing patterns of diverse\n"
         "neocortical neurons. Trends in Neurosciences 13(3), 99-104. Gray, C. M. and McCormick, D. A. (1996). Chattering\n"
         "cells: superficial pyramidal neurons contributing to the generation of synchronous oscillations in the visual\n"
         "cortex. Science 274(5284), 109-113. Bekkers, J. M. and Stevens, C. F. (1991). Excitatory and inhibitory autaptic\n"
         "currents in isolated hippocampal neurons maintained in cell culture. PNAS 88(17), 7834-7838. Varela, J. A., Sen,\n"
         "K., Gibson, J., Fost, J., Abbott, L. F. and Nelson, S. B. (1997). A quantitative description of short-term\n"
         "plasticity at excitatory synapses in layer 2/3 of rat primary visual cortex. Journal of Neuroscience 17(20),\n"
         "7926-7940. Pasquale, V., Massobrio, P., Bologna, L. L., Chiappalone, M. and Martinoia, S. (2008). Self-organization\n"
         "and neuronal avalanches in networks of dissociated cortical neurons. Neuroscience 153(4), 1354-1369. Gal, A.,\n"
         "Eytan, D., Wallach, A., Sandler, M., Schiller, J. and Marom, S. (2010). Dynamics of excitability over extended\n"
         "timescales in cultured cortical neurons. Journal of Neuroscience 30(48), 16332-16342. Ito, S., Yeh, F.-C., Hiolski,\n"
         "E., Rydygier, P., Gunning, D. E., Hottowy, P., Timme, N., Litke, A. M. and Beggs, J. M. (2014). Large-scale,\n"
         "high-resolution multielectrode-array recording depicts functional network differences of cortical and hippocampal\n"
         "cultures. PLoS ONE 9(8), e105324. Rall, W. (1967). Distinguishing theoretical synaptic potentials computed for\n"
         "different soma-dendritic distributions of synaptic input. Journal of Neurophysiology 30(5), 1138-1168. ")
if "Barthó, P., Hirase" not in s:
    s = s.replace(refs_old, extra + refs_old, 1)
# drop references no longer cited
for drop in ("Sanchez-Vives, M. V. and McCormick, D. A.\n(2000). Cellular and network mechanisms of rhythmic recurrent activity in neocortex. Nature Neuroscience 3(10),\n1027-1034. ",):
    s = s.replace(drop, "")
p.write_text(s, encoding="utf-8", newline="\n")
q = Path("tasks/task-393545/instruction.md"); t = q.read_text(encoding="utf-8")
a = "The background term is the product of a within-block shape and a network-state level."
assert a in t
t = t.replace(a, "The background term is the product of a within-block shape and a slowly varying excitability level.")
q.write_text(t, encoding="utf-8", newline="\n")
print("text fixes applied; 'network-state' left in README:", s.count("network-state"), " Sanchez-Vives left:", s.count("Sanchez-Vives"))
