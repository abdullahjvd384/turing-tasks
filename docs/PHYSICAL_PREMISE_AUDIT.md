# Physical-premise audit of all tasks (2026-11-01)

Trigger: #393545 v1.0.0 failed the Task Data Validation auto review, Scientific validity check 10 (physical premise):
a power-law response kernel to 600 ms (c 1-10 ms, gamma 0.4-0.9), ported from order flow, was told as direct
monosynaptic evocation. Rule added: CLAUDE.md Science design "Physical premise", docs/REVIEW_CHECKS.md B1.9.
This audit (read-only subagent, quick reads of README / instruction / generator SPECS) checked every other task for
the same defect. Nothing was changed in the audited tasks; each owner session decides. Verdicts are the auditor's
judgement against typical literature values, not reviewer verdicts.

| Task | Mechanism | Key generated quantities | Verdict | Register |
|---|---|---|---|---|
| 381730, 390027 | order-flow Hawkes | Lomax c 1-10 s, gamma .4-.9, cut 600 s; regimes 7-20 min | plausible | not uploaded |
| 393492, 394683, 404460 | thin-market trades, bursts, TWAP plans | c 2.2-16 s; levels 25-60 min | plausible | 10-31 / 11-01 / not uploaded |
| 393534, 381774, 392739, 392708, 404444 | animal counter-calling | c 2.2-16 s, gamma .42-.88, cut 600 s: median 4-18 s, 9-14 % of responses after 100 s | QUESTIONABLE | 393534, 381774, 392739, 392708 uploaded |
| 393474 | counter-calling, salience dispersion | c 2.2-16 s, gamma 0.80-1.35: median 2-11 s, 1-16 % after 100 s | questionable (lower risk) | 10-31 |
| 392762 | production-line stop cascades | level x e^1.1 jumps every 4.7-8.5 min, told as batch / ambient / crew (hours) | QUESTIONABLE | not uploaded |
| 392869 | live-stream engagement | tips as frequent as chat messages; audience x3 jumps every ~5 min | QUESTIONABLE | not uploaded |
| 393406 | parcel-hub faults | flow x3 jumps every ~5 min without a stated mechanism | questionable (low) | not uploaded |
| 393413, 393540 | trading-system alerts, batch-pipeline errors | c 3-30 s; regimes 5-13 min | plausible | 393540 10-21 (L2-rejected) |
| 382876 | incubation from exported cases | COVID-like medians, growth 0.12-0.30/d | plausible | not uploaded |
| 392870 | malware dormancy, public-Wi-Fi tickets | epidemic-style exponential attack growth and incubation-shaped dormancy without a cyber rationale | QUESTIONABLE | not uploaded |
| 393490 | force-clamp diffusion | D 0.2-1.5 nm^2/ms, ms-s disorder | plausible | not uploaded |

Suggested fixes (owner sessions):
1. Vocal family: counter-calling replies are fast (frog antiphony 0.1-0.5 s, Gerhardt and Huber 2002; songbird
   countersinging about 1-5 s, Todt and Naguib 2000; zebra-finch call-response within about 1-2 s, Stowell et al.
   2016). Minimal fix without new data: re-tell the mechanism as evoked calling over seconds to minutes (vocal
   contagion / social facilitation, chorus joining, mobbing recruitment, intergroup replies), delete "response delays
   of seconds match counter-calling", state the measured share of responses beyond 60 s and 100 s per file, cite the
   contagion / mobbing literature. Keeping "counter-calling" needs c about 0.2-2 s, cut 30-60 s (regeneration).
   Four are uploaded: platform copies at risk under check 10.
2. 392762: re-tell the level as fast drivers (infeed surges, short material-feed disturbances, operator
   interventions) or lengthen the dwell.
3. 392869: re-tell type 2 as a frequent event logged to the minute, or lower its rate to about 0.1 x chat; re-tell
   audience jumps as raid / host events. Its instruction.md also still says "Evaluation uses six hidden datasets" and
   "During grading" (banned framing).
4. 393406: re-tell the level as dock-door / trailer switching changing the induction flow.
5. 392870: re-tell the source as a self-propagating worm inside a hotel chain's shared guest network; justify the
   dormancy spread (randomised sleep timers) or cite it.
