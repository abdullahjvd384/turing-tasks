# Stated restriction on G, checked for every literature

`instruction.md` states that the standard deviation of $ G $ is at most 0.5 and that less
than $ 10^{-6} $ of its mass lies outside $ [-3, 3] $. Exact values from the generator's
parameters (`tests/generate_data.py`, closed-form CDFs):

| Literature | $ G $ family | Mean (truth) | SD | Mass outside $ [-3, 3] $ | Restriction holds |
|---|---|---|---|---|---|
| literature_1 | gamma | 0.220 | 0.260 | 2.6e-07 | yes |
| literature_2 | normal | 0.180 | 0.240 | 3.5e-32 | yes |
| literature_3 | gamma | 0.300 | 0.280 | 2.0e-08 | yes |
| hidden_1 | gamma | 0.200 | 0.250 | 3.4e-07 | yes |
| hidden_2 | normal | 0.120 | 0.220 | 1.9e-39 | yes |
| hidden_3 | mix | 0.235 | 0.257 | 5.2e-43 | yes |
| hidden_4 | normal | 0.150 | 0.250 | 2.1e-30 | yes |
| hidden_5 | normal | 0.200 | 0.250 | 2.0e-29 | yes |
| hidden_6 | normal | 0.180 | 0.250 | 8.2e-30 | yes |

Consequence: for any $ G $ in the stated class, the mass outside $ [-3, 3] $ changes the mean by at
most $ \sqrt{10^{-6} \times 0.5^2} = 0.0005 $ (Cauchy–Schwarz), so a vanishing
far-tail mass cannot move the mean by a visible amount.
