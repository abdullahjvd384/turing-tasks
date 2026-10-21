"""Candidate v4 hidden designs for #382876. Each candidate maps hidden_k -> a full generator spec.

v4 changes against v3c: many more short stays (one-day stays identify the daily onset-offset law, which separates
the relative risk of the visit days from a shift of the incubation period) and relative-risk profiles that use the
whole stated class (arrival factor for days 0-5 since arrival x departure factor for days 0-5 until departure,
1 from day 6 on), varied across files. Epidemic curves, arrival patterns, incubation distributions, T and T_B are
kept from v3c."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "provenance"))
import generate_data as G                                       # noqa: E402

S = G.S
SHORT = S(12, 8, 7, 7, 7, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1)    # stays 1-21 days, many short ones
SHORTER = S(18, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1)  # stays 1-21 days, more one-day stays


def _v4(name, seed, stays, exposure, **extra):
    spec = copy.deepcopy(G.SPECS[name])
    spec.update(seed=seed, stay_probs=stays, exposure=exposure, **extra)
    return spec


CANDIDATES = {
    "a": {
        "hidden_1": _v4("hidden_1", 382876511, SHORTER, dict(departure=[8.0, 3.0, 1.5])),
        "hidden_2": _v4("hidden_2", 382876512, SHORT, dict(arrival=[0.4, 0.7], departure=[6.0, 2.5])),
        "hidden_3": _v4("hidden_3", 382876513, SHORTER, dict(arrival=[3.0, 2.0, 1.4], departure=[3.0])),
        "hidden_4": _v4("hidden_4", 382876514, SHORT, dict(arrival=[0.5, 0.8], departure=[6.0, 3.0, 1.8, 1.3])),
        "hidden_5": _v4("hidden_5", 382876515, SHORTER, dict(arrival=[2.5, 1.8, 1.3, 1.1], departure=[2.0, 1.5])),
        "hidden_6": _v4("hidden_6", 382876516, SHORTER, dict(arrival=[1.0, 1.0, 1.8, 2.2, 1.6])),
    },
}

# b: candidate a failed the profile check on hidden_2/4/5/6 (one-day stays 200-300 on 2/4/6; hidden_5 only on its
# long q95 tail). Infection probability is proportional to stay length, so one-day visitors must be a large share
# of the visitors to give enough one-day cases.
VSHORT = S(40, 10, 8, 7, 6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1)  # stays 1-21 days, 40% one-day visits
CANDIDATES["b"] = dict(CANDIDATES["a"])
CANDIDATES["b"].update({
    "hidden_2": _v4("hidden_2", 382876522, VSHORT, dict(arrival=[0.4, 0.7], departure=[6.0, 2.5])),
    "hidden_4": _v4("hidden_4", 382876524, VSHORT, dict(arrival=[0.5, 0.8], departure=[6.0, 3.0, 1.8, 1.3])),
    "hidden_5": _v4("hidden_5", 382876525, VSHORT, dict(arrival=[2.5, 1.8, 1.3, 1.1], departure=[2.0, 1.5])),
    "hidden_6": _v4("hidden_6", 382876526, VSHORT, dict(arrival=[1.0, 1.0, 1.8, 2.2, 1.6])),
})

# c: at 12,000 cases the median's standard error is ~0.075 d, so a boundary 3 log-likelihood units from the best
# fit needs ~0.19 d of distance: a 0.20 tolerance fails on ordinary sampling noise (b: hidden_2 free fit +0.179).
# Twice the cases (standard error ~0.053) with the stay mixes of a/b and new seeds.
CANDIDATES["c"] = {
    "hidden_1": _v4("hidden_1", 382876531, SHORTER, dict(departure=[8.0, 3.0, 1.5]), n=24000),
    "hidden_2": _v4("hidden_2", 382876532, VSHORT, dict(arrival=[0.4, 0.7], departure=[6.0, 2.5]), n=24000),
    "hidden_3": _v4("hidden_3", 382876533, SHORTER, dict(arrival=[3.0, 2.0, 1.4], departure=[3.0]), n=22000),
    "hidden_4": _v4("hidden_4", 382876534, VSHORT, dict(arrival=[0.5, 0.8], departure=[6.0, 3.0, 1.8, 1.3]), n=24000),
    "hidden_5": _v4("hidden_5", 382876535, VSHORT, dict(arrival=[2.5, 1.8, 1.3, 1.1], departure=[2.0, 1.5]), n=22000),
    "hidden_6": _v4("hidden_6", 382876536, VSHORT, dict(arrival=[1.0, 1.0, 1.8, 2.2, 1.6]), n=22000),
}

# d: c with hidden_5's slow component shortened (q95 13.38 -> 11.23 d; still a shouldered gamma mixture, unimodal,
# |f'| <= 0.10, |f''| <= 0.09): at q95 13.4 the 95th percentile had a standard error ~0.15 d and a low bias, and
# truth - 0.50 was only 2.15 units from the best fit.
CANDIDATES["d"] = dict(CANDIDATES["c"])
CANDIDATES["d"]["hidden_5"] = _v4("hidden_5", 382876545, VSHORT, dict(arrival=[2.5, 1.8, 1.3, 1.1], departure=[2.0, 1.5]),
                                  n=22000, incubation=dict(kind="gamma_mixture",
                                                           params=dict(components=[(0.8, 6.0, 0.75), (0.2, 7.0, 1.3)])))
