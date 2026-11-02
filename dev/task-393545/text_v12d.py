"""v1.2.0 text fixes after the last strict premise review (no data change): depression-recovery numbers per form
(resource: a single spike's deficit refills in U T), count-form step recovery disclosed with its integrated-deficit
equivalent, slow components as a tonic factor, the level described as a background level (it scales the background
only), excitatory units and shared depression, artifact gaps without stimulation, citation scopes."""
from pathlib import Path

T = Path("tasks/task-393545")


def patch(path, R):
    p = T / path
    s = p.read_text(encoding="utf-8")
    for a, b in R:
        assert s.count(a) == 1, (str(p), a[:80], s.count(a))
        s = s.replace(a, b)
    p.write_text(s, encoding="utf-8", newline="\n")
    return s


s = patch("README.md", [
 ("and the background carries a randomly varying excitability level of unstated form.",
  "and the background carries a randomly varying level of unstated form."),
 ("4. **Hidden persistent excitability level.** The background varies with a per-neuron level",
  "4. **Hidden persistent background level.** The background varies with a per-neuron level"),
 ("Recurrent excitation and short-term depression shape the cascades (Eytan and Marom 2006). $ A $ is the effective",
  "Recurrent excitation and short-term depression shape the cascades (Levina, Herrmann and Geisel 2007). The three\n"
  "units are taken as excitatory (pyramidal-like) neurons. $ A $ is the effective"),
 ("| 0-0.75 expected spikes per presynaptic spike at rest (effective coupling); reduced in activity by depression |",
  "| 0-0.75 expected spikes per presynaptic spike at rest (effective coupling); activity-weighted $ A[i][j] \\bar e_j $ at most 0.48 (hidden_6), at most 0.23 on the other hidden sets |"),
 ("sparse cultures form stronger connections between recorded pairs than dense ones (hippocampal cultures); cultures sustain repeated cascades | Barthó et al. 2004; English et al. 2017; Pernice et al. 2011; Ivenshitz and Segal 2010; Biffi et al. 2013; Eytan and Marom 2006 |",
  "the direct part rests on strong unitary connections: sparse cultures form stronger connections between recorded pairs than dense ones (hippocampal cultures) | Barthó et al. 2004; English et al. 2017; Pernice et al. 2011; Ivenshitz and Segal 2010; Biffi et al. 2013 |"),
 ("| intrinsically bursting cortical cells fire 2-5 spikes at 150-300 Hz after an afterdepolarisation, chattering cells at 350-700 Hz; autapses are common in cultured neurons | Connors and Gutnick 1990; Gray and McCormick 1996; Bekkers and Stevens 1991 |",
  "| intrinsically bursting cortical cells fire 2-5 spikes at 150-300 Hz after an afterdepolarisation; recurrent and autaptic re-excitation follows at synaptic delays (the slower generated self-delays); autapses are common in cultured neurons | Connors and Gutnick 1990; Bekkers and Stevens 1991 |"),
 ("| depression | mean efficacy at the spikes 0.50-0.81; recovery complete within 200-480 ms of silence (half of the deficit within 110-240 ms for the gradual forms); release fraction 0.3-0.6 per spike |",
  "| depression | mean efficacy at the spikes 0.50-0.81; release fraction 0.3-0.6 per spike; recovery complete within 500 ms of silence: a single spike's deficit refills linearly in 77-288 ms (resource form; a fully drained resource in its $ T $ of 220-480 ms) or 250-480 ms (age factors), or returns in one step at the end of the count window (200-480 ms) |"),
 ("recovery accelerates with activity through calcium-dependent replenishment | Tsodyks and Markram 1997; Varela et al. 1997; Abbott et al. 1997; Dittman and Regehr 1998; Wang and Kaczmarek 1998; Zucker and Regehr 2002 |",
  "recovery accelerates with activity through calcium-dependent replenishment (non-cortical synapses) | Tsodyks and Markram 1997; Varela et al. 1997; Abbott et al. 1997; Zucker and Regehr 2002; Dittman and Regehr 1998 and Wang and Kaczmarek 1998 (non-cortical) |"),
 ("| excitability level (per neuron) |", "| background level (per neuron) |"),
 ("| intermittent fluctuations of single cultured cortical neurons' excitability over seconds and longer | Gal et al. 2010 |",
  "| slowly varying spontaneous drive (input from unrecorded neurons, intrinsic spontaneous firing); intermittent fluctuations of single cultured cortical neurons over seconds and longer | Gal et al. 2010 |"),
 ("| blanking of stimulation artifacts and electrical-noise or baseline excursions |",
  "| amplifier saturation and recovery after electrical-noise or baseline excursions |"),
 ("presynaptic unit for all its targets including itself (an autaptic or intrinsic burst spike lacks the axonal part\n"
  "of the latency); presynaptic depression shared by all targets and also scaling the self term;",
  "presynaptic unit for all its targets including itself (an autaptic or intrinsic burst spike lacks the axonal part\n"
  "of the latency); presynaptic depression shared by all targets, which holds for synapses of pyramidal neurons onto\n"
  "excitatory targets (they depress; Tsodyks and Markram 1997; Markram, Wang and Tsodyks 1998) and for the self term\n"
  "reads as a burst propensity that falls with recent firing;"),
 ("recovery from depression complete within 500 ms,\n"
  "which the stated 500-ms rule needs: the generated half-recovery (110-240 ms) is 1.1 to 5 times faster than the\n"
  "cited cortical fits of the fast component, and slow components of seconds are omitted;",
  "recovery from depression complete within 500 ms,\n"
  "which the stated 500-ms rule needs: it is faster than the cited cortical fits (a single spike's deficit is half\n"
  "refilled after 38-144 ms in the resource form and 125-240 ms with age factors, against about 260-550 ms for the fast\n"
  "component) and linear rather than exponential; the count form recovers in one step at the end of its window (its\n"
  "time-integrated deficit after one spike equals that of an exponential recovery of utilisation\n"
  "$ \\kappa/(1+\\kappa) $ = 0.29-0.5 with time constant $ W $ = 200-480 ms); slow components with time constants of\n"
  "seconds average over tens of spikes at 1.9-3.4 Hz, act as a nearly constant factor and are read as part of the\n"
  "resting efficacy 1;"),
 ("excitability levels independent per neuron (in cultures part of the slow\nexcitability fluctuation is shared);",
  "background levels independent per neuron (in cultures part of the slow\nfluctuation is shared); the level scales the background only (an intrinsic gain fluctuation would also scale the\nevoked term);"),
 ("times an exogenous excitability level with one", "times an exogenous background level with one"),
 ("| `nolevel` | no excitability level (within-block profile only), rest exact |",
  "| `nolevel` | no background level (within-block profile only), rest exact |"),
 ("355-405. Eytan, D. and Marom, S. (2006). Dynamics and effective topology underlying synchronization in networks of\n"
  "cortical neurons. Journal of Neuroscience 26(33), 8465-8476. ",
  "355-405. Markram, H., Wang, Y. and Tsodyks, M. (1998). Differential signaling via the same axon of neocortical\n"
  "pyramidal neurons. Proceedings of the National Academy of Sciences 95(9), 5323-5328. "),
])
for w in ("Eytan and Marom", "Gray and McCormick", "chattering", "stimulation artifact", "excitability level", "110-240"):
    print(f"{w!r} left in README: {s.count(w)}")
if "Gray and McCormick" not in s.split("References:")[0]:
    s = s.replace("Gray, C. M. and McCormick, D. A. (1996). Chattering\ncells: superficial pyramidal neurons contributing to the generation of synchronous oscillations in the visual\ncortex. Science 274(5284), 109-113. ", "")
    (T / "README.md").write_text(s, encoding="utf-8", newline="\n")
    print("Gray and McCormick reference removed:", "Gray, C. M." not in s)

patch("instruction.md", [
 ("The background term is the product of a within-block shape and a slowly varying excitability level.",
  "The background term is the product of a within-block shape and a slowly varying background level."),
])
print("v12d applied")
