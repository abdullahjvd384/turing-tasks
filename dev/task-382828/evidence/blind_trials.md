# Blind trials (task #382828)

Each trial gave a Claude Opus 5.5 agent only a brief with the text of the instruction (with the
tolerances of that version), the three development surveys and a Python environment equal to
the task image's packages. The agents worked in a sandbox outside the repository and never saw
the hidden surveys, the generator or the reference. Their programs were then graded on the hidden
surveys. All grades are in `blind_trial_grades.json`; the programs of the last rounds are
re-graded by the real verifier image as controls (`control_results.json`).

Errors below are estimate minus truth; "quantile" is the largest absolute error over the graded
scatter quantiles of a survey.

## Earlier versions (superseded)

| Version | Trial | Approach | Hidden result |
|---|---|---|---|
| v1: one population, width-dependent spread | low, 21 min | measured width treated as exact, no validation | **reward 0**: slope +0.26 … +0.46 |
| v1 | high, 3 h 45 min | full selection + errors-in-variables likelihood, flexible scatter of fixed shape | reward 1 |
| v2: two populations, fraction rising with η; zero-point and slope graded | low, 33 min | normal width function, normal scatter | **reward 0**: slope +0.18 … +0.64 |
| v2 | high, 3 h 10 min | found that the skewness changes sign with η; width-dependent mixture | reward 1 |
| v4: v2 structure with quantiles graded at η = 2.3 and 2.7 | low, 71 min | two-component mixture, every parameter **linear in η** | reward 1 (quantile errors 0.065–0.104 against 0.11) |
| v4 | high, stopped after 83 min | log-spline scatter density with coefficients **linear in η** | not graded; reference-quality errors in its own tests |

**Lesson of v4.** Asking for scatter quantiles makes an η-dependent mixture the default choice,
and a dependence in one direction was exactly the hidden structure.

## First v5 build (dip of the under-luminous fraction centred on the graded widths; abandoned)

| Trial | Approach | Result |
|---|---|---|
| low (stopped after 20 min) | mixture with weight and separation piecewise linear on **knots at the graded widths** (2.3, 2.55, 2.8) | snapshot on that build's hidden surveys: passes 5 of 6, fails hidden_1 by 0.117 against 0.09 |
| high (stopped after 40 min) | P-spline scatter density with **low-order polynomials in η** | not graded on that build |

**Lesson.** The graded line widths tell an agent where to put its resolution. In the final design
the structure lies between them.

Both programs were written for the same instruction as the final version and are kept as
controls. On the final hidden surveys:

| Program | Quantile error, hidden_1 … hidden_6 | Largest slope error | Verdict |
|---|---|---|---|
| quick, knots at the graded widths | 0.250, 0.138, 0.156, 0.268, 0.254, 0.196 | +0.189 | **fails** 5 of 6 on the quantiles |
| careful, polynomial in η | 0.211, 0.196, 0.196, 0.163, 0.191, 0.227 | +0.301 | **fails** all six |

## Final version (v5b: structure between the graded widths; tolerances 0.03 / 0.13 / 0.15)

TRIALS_V5B
