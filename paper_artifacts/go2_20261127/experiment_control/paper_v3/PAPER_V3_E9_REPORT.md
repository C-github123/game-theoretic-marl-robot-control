# paper_v3 E9 report: single policy matched in objective, training budget and parameter count

Preregistration SHA-256: `286693cde53fdde583b682e5bd406f9d003cb49abc4ef4dcdeac49a026c99d59`

Completed evaluations: C0/low_friction=20, C0/nominal=20, C0/push_x1.5=20, E9/low_friction=20, E9/nominal=20, E9/push_x1.5=20, V3/low_friction=20, V3/nominal=20, V3/push_x1.5=20

Reward r = R_D + 0.5 (C_stance + C_swing) verified at every training step in all 20 runs (largest absolute deviation 2.98e-08; mean absolute role-specific part 0.01664 per step). Parameter counts as registered in all 20 runs: actor 389682, critic 387625.

Two-sided permutation tests (B=1e6, rng 20261122), Welch CI, Hedges g; diff = first minus second.
Comparability margin for the wording rule: +/-9.38 falls/100 episodes.

## Primary (low_friction, falls per 100 episodes)

| Test | First mean +/- SD | Second mean +/- SD | Diff [95% CI] | Hedges g | raw p | supported / wording |
| --- | --- | --- | --- | --- | --- | --- |
| H10: V3 vs E9_single_matched | 4.444 +/- 7.103 | 12.596 +/- 14.026 | -8.152 [-15.352, -0.953] | -0.72 | 0.0247 | True / selected has fewer falls |

Interpretation rule: the selected configuration has fewer low-friction falls than the matched single policy.

## Secondary (raw p, descriptive)

| Test | First mean +/- SD | Second mean +/- SD | Diff [95% CI] | Hedges g | raw p | supported / wording |
| --- | --- | --- | --- | --- | --- | --- |
| V3 vs E9, low_friction, falls per robot-minute | 0.106 +/- 0.185 | 0.358 +/- 0.461 | -0.252 [-0.481, -0.023] | -0.70 | 0.0266 | - |
| V3 vs E9, low_friction, % environments with a fall within 30 s | 4.336 +/- 7.057 | 13.271 +/- 15.963 | -8.936 [-16.955, -0.916] | -0.71 | 0.0261 | - |
| V3 vs E9, low_friction, time to first fall, capped at 30 s (s) | 28.770 +/- 1.989 | 26.291 +/- 4.523 | 2.479 [0.209, 4.750] | 0.70 | 0.029 | - |
| V3 vs E9, push_x1.5, falls per 100 episodes | 43.407 +/- 34.803 | 50.024 +/- 36.673 | -6.617 [-29.505, 16.271] | -0.18 | 0.558 | - |
| C0 vs E9, low_friction, falls per 100 episodes | 23.207 +/- 12.571 | 12.596 +/- 14.026 | 10.610 [2.081, 19.140] | 0.78 | 0.0171 | - |
| C0 vs E9, push_x1.5, falls per 100 episodes | 49.961 +/- 37.662 | 50.024 +/- 36.673 | -0.063 [-23.859, 23.733] | -0.00 | 0.995 | - |

## Descriptive

| Group | Condition | n | Falls/100 ep | Falls/robot-min | % env with a fall | First fall (s) | Tracking (m/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V3 | low_friction | 20 | 4.44 +/- 7.10 | 0.106 +/- 0.185 | 4.34 +/- 7.06 | 28.77 +/- 1.99 | 0.0676 +/- 0.0390 |
| V3 | nominal | 20 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | 0.00 +/- 0.00 | 30.00 +/- 0.00 | 0.0309 +/- 0.0031 |
| V3 | push_x1.5 | 20 | 43.41 +/- 34.80 | 3.398 +/- 3.567 | 46.41 +/- 41.85 | 19.65 +/- 10.09 | 0.2620 +/- 0.0365 |
| C0 | low_friction | 20 | 23.21 +/- 12.57 | 0.674 +/- 0.450 | 23.84 +/- 13.59 | 23.28 +/- 3.86 | 0.0755 +/- 0.0444 |
| C0 | nominal | 20 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | 0.00 +/- 0.00 | 30.00 +/- 0.00 | 0.0339 +/- 0.0028 |
| C0 | push_x1.5 | 20 | 49.96 +/- 37.66 | 5.432 +/- 5.416 | 49.38 +/- 42.38 | 18.89 +/- 9.95 | 0.3230 +/- 0.0454 |
| E9 | low_friction | 20 | 12.60 +/- 14.03 | 0.358 +/- 0.461 | 13.27 +/- 15.96 | 26.29 +/- 4.52 | 0.1770 +/- 0.1635 |
| E9 | nominal | 20 | 0.00 +/- 0.00 | 0.000 +/- 0.000 | 0.00 +/- 0.00 | 30.00 +/- 0.00 | 0.0430 +/- 0.0047 |
| E9 | push_x1.5 | 20 | 50.02 +/- 36.67 | 5.104 +/- 4.924 | 50.70 +/- 43.58 | 17.57 +/- 11.12 | 0.3178 +/- 0.0589 |

## Per-seed falls/100 episodes (low_friction / push_x1.5 / nominal)

| Seed | V3 | C0 | E9 |
| --- | --- | --- | --- |
| 201 | 5.71 / 68.28 / 0.00 | 32.63 / 16.20 / 0.00 | 3.94 / 0.00 / 0.00 |
| 202 | 3.58 / 0.39 / 0.00 | 41.35 / 80.02 / 0.00 | 7.25 / 59.62 / 0.00 |
| 203 | 0.58 / 76.14 / 0.00 | 31.37 / 0.19 / 0.00 | 0.00 / 77.21 / 0.00 |
| 204 | 20.87 / 13.66 / 0.00 | 18.47 / 83.76 / 0.00 | 4.66 / 11.42 / 0.00 |
| 205 | 0.00 / 62.38 / 0.00 | 6.40 / 0.00 / 0.00 | 17.68 / 0.00 / 0.00 |
| 206 | 7.41 / 77.51 / 0.00 | 4.83 / 71.43 / 0.00 | 6.40 / 83.27 / 0.00 |
| 207 | 25.69 / 0.00 / 0.00 | 20.12 / 5.71 / 0.00 | 34.11 / 0.00 / 0.00 |
| 208 | 2.48 / 77.92 / 0.00 | 21.23 / 88.50 / 0.00 | 2.66 / 30.25 / 0.00 |
| 209 | 0.58 / 54.73 / 0.00 | 24.26 / 77.82 / 0.00 | 0.58 / 21.11 / 0.00 |
| 210 | 0.19 / 0.00 / 0.00 | 28.99 / 84.35 / 0.00 | 40.67 / 78.43 / 0.00 |
| 211 | 0.19 / 0.00 / 0.00 | 6.40 / 59.37 / 0.00 | 0.78 / 72.07 / 0.00 |
| 212 | 0.39 / 86.14 / 0.00 | 7.91 / 88.56 / 0.00 | 2.85 / 88.04 / 0.00 |
| 213 | 9.86 / 78.90 / 0.00 | 18.86 / 0.00 / 0.00 | 13.07 / 79.82 / 0.00 |
| 214 | 0.00 / 62.02 / 0.00 | 7.25 / 74.95 / 0.00 | 9.70 / 79.55 / 0.00 |
| 215 | 2.48 / 78.68 / 0.00 | 14.09 / 74.23 / 0.00 | 7.25 / 0.00 / 0.00 |
| 216 | 0.19 / 0.00 / 0.00 | 43.61 / 78.62 / 0.00 | 0.00 / 86.61 / 0.00 |
| 217 | 0.78 / 50.05 / 0.00 | 36.08 / 86.97 / 0.00 | 2.48 / 64.71 / 0.00 |
| 218 | 6.74 / 68.88 / 0.00 | 30.62 / 0.00 / 0.00 | 41.49 / 84.15 / 0.00 |
| 219 | 1.16 / 12.48 / 0.00 | 39.69 / 28.55 / 0.00 | 28.49 / 0.00 / 0.00 |
| 220 | 0.00 / 0.00 / 0.00 | 29.96 / 0.00 / 0.00 | 27.89 / 84.22 / 0.00 |
