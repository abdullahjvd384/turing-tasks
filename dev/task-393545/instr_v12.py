r"""instruction.md v1.2.0 edits (Claude, for disclosure; listed in PROJECT_LOG section 14)."""
from pathlib import Path

p = Path("tasks/task-393545/instruction.md")
s = p.read_text(encoding="utf-8")
R = [
    (r"Times are spike times in milliseconds on one clock, sorted, and recorded to 0.001 ms resolution; neuron labels are 0, 1, and 2.",
     r"Times are spike times in milliseconds on one clock, sorted, and sampled at 20 kHz (multiples of 0.05 ms); neuron labels are 0, 1, and 2."),
    (r"\lambda_i(t) = L_i(t) \, s_i(t) + \sum_{k : t_k < t} A[i][j_k] \, e_k \, g_{j_k}(t - t_k),",
     r"\lambda_i(t) = h_i(t) \Big( L_i(t) \, s_i(t) + \sum_{k : t_k < t} A[i][j_k] \, e_k \, g_{j_k}(t - t_k) \Big),"),
    (r"fired by neuron $ j_k $ at time $ t_k $ with synaptic efficacy $ e_k $. The delay density $ g_j $ depends only on the firing neuron $ j $: it is a probability density of the delay $ s $ in ms, proportional to the truncated power law $ (1 + s/c_j)^{-(1+\gamma_j)} $ for $ 0 \le s \le 100 $ and zero beyond 100 ms, with unknown $ c_j $ (in ms) and $ \gamma_j $ satisfying $ 1 \le c_j \le 5 $ and $ 1 \le \gamma_j \le 2 $. Here $ A[i][j] $ is the expected number of neuron-$ i $ spikes directly evoked by one neuron-$ j $ spike of efficacy 1, with rows identifying the evoked neuron and columns the firing neuron.",
     r"fired by neuron $ j_k $ at time $ t_k $ with synaptic efficacy $ e_k $. The transmission filter $ g_j $ depends only on the firing neuron $ j $: it is a probability density of the delay $ s $ in ms, proportional to the alpha function $ (s - d_j) \, e^{-(s - d_j)/\tau_j} $ for $ d_j \le s \le 100 $ and zero otherwise, with unknown latency $ d_j $ and time constant $ \tau_j $ (both in ms) satisfying $ 2 \le d_j \le 4 $ and $ 1.5 \le \tau_j \le 6 $. The factor $ h_i(t) $ is the excitability of neuron $ i $ (refractoriness): with $ u $ the time in ms since its own latest spike, $ h_i(t) = 0 $ for $ u < 2 $, $ h_i(t) = (u - 2)/3 $ for $ 2 \le u < 5 $, and $ h_i(t) = 1 $ for $ u \ge 5 $ or before its first spike in the block; it acts on the true spike times, before the sampling. Here $ A[i][j] $ is the expected number of neuron-$ i $ spikes directly evoked by one neuron-$ j $ spike of efficacy 1 at full excitability ($ h_i = 1 $), with rows identifying the evoked neuron and columns the firing neuron."),
    (r"Each additional dataset contains between 17,000 and 26,000 recorded spikes, at most as many as the largest development dataset.",
     r"Each additional dataset contains between 16,000 and 24,000 recorded spikes, at most as many as the largest development dataset."),
]
for a, b in R:
    assert a in s, a[:80]
    s = s.replace(a, b)
p.write_text(s, encoding="utf-8", newline="\n")
print("instruction v1.2 written")
