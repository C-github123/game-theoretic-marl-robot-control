# paper_v3 E8 report: allocation sign structure at the selected configuration

Preregistration SHA-256: `95374f96211397cac9e52677b459d4f76a3c789828a0ecec7bda1f4e1e020e4c`

Completed evaluations: C0/low_friction=20, C0/nominal=20, C0/push_x1.5=20, E8_one_sided/low_friction=20, E8_one_sided/nominal=20, E8_one_sided/push_x1.5=20, E8_reversed/low_friction=20, E8_reversed/nominal=20, E8_reversed/push_x1.5=20, E8_same_sign/low_friction=20, E8_same_sign/nominal=20, E8_same_sign/push_x1.5=20, E8_swing_only/low_friction=20, E8_swing_only/nominal=20, E8_swing_only/push_x1.5=20, V3/low_friction=20, V3/nominal=20, V3/push_x1.5=20

Realized (stance, swing) coefficients verified by the frozen allocation guard in all 20 runs: E8_same_sign [(1.0, 1.0)]; E8_reversed [(-1.0, 1.0)]; E8_one_sided [(2.0, 0.0)]; E8_swing_only [(0.0, -2.0)]

Two-sided permutation tests (B=1e6, rng 20261122), Welch CI, Hedges g; diff = first minus second; falls/100 episodes.
Comparability margin for the wording rule: +/-9.38 falls/100 episodes.

## Primary (low_friction; Holm over H6-H9)

| Test | First mean +/- SD | Second mean +/- SD | Diff [95% CI] | Hedges g | raw p | Holm-4 p / supported / wording |
| --- | --- | --- | --- | --- | --- | --- |
| H6: V3 vs E8_same_sign | 4.44 +/- 7.10 | 5.01 +/- 6.15 | -0.56 [-4.82, 3.69] | -0.08 | 0.794 | 1 / False / comparable |
| H7: V3 vs E8_reversed | 4.44 +/- 7.10 | 23.07 +/- 15.30 | -18.63 [-26.37, -10.89] | -1.53 | 8e-06 | 2.4e-05 / True / selected has fewer falls |
| H8: V3 vs E8_one_sided | 4.44 +/- 7.10 | 3.44 +/- 6.08 | 1.00 [-3.24, 5.24] | 0.15 | 0.645 | 1 / False / comparable |
| H9: V3 vs E8_swing_only | 4.44 +/- 7.10 | 31.52 +/- 21.22 | -27.07 [-37.42, -16.73] | -1.68 | 1e-06 | 4e-06 / True / selected has fewer falls |

All four supported: False. Interpretation rule: the reduction is NOT specific to the antisymmetric form; not supported for: E8_same_sign, E8_one_sided.

## Secondary (raw p, descriptive)

| Test | First mean +/- SD | Second mean +/- SD | Diff [95% CI] | Hedges g | raw p | Holm-4 p / supported / wording |
| --- | --- | --- | --- | --- | --- | --- |
| V3 vs E8_same_sign, push_x1.5 | 43.41 +/- 34.80 | 48.06 +/- 35.36 | -4.65 [-27.11, 17.81] | -0.13 | 0.673 | - |
| V3 vs E8_reversed, push_x1.5 | 43.41 +/- 34.80 | 33.07 +/- 37.17 | 10.34 [-12.71, 33.40] | 0.28 | 0.37 | - |
| V3 vs E8_one_sided, push_x1.5 | 43.41 +/- 34.80 | 42.04 +/- 32.77 | 1.37 [-20.27, 23.01] | 0.04 | 0.898 | - |
| V3 vs E8_swing_only, push_x1.5 | 43.41 +/- 34.80 | 80.76 +/- 23.34 | -37.35 [-56.41, -18.29] | -1.24 | 0.000362 | - |
| E8_same_sign vs C0, low_friction | 5.01 +/- 6.15 | 23.21 +/- 12.57 | -18.20 [-24.62, -11.79] | -1.80 | 3e-06 | - |
| E8_same_sign vs C0, push_x1.5 | 48.06 +/- 35.36 | 49.96 +/- 37.66 | -1.90 [-25.29, 21.48] | -0.05 | 0.87 | - |
| E8_reversed vs C0, low_friction | 23.07 +/- 15.30 | 23.21 +/- 12.57 | -0.13 [-9.11, 8.84] | -0.01 | 0.975 | - |
| E8_reversed vs C0, push_x1.5 | 33.07 +/- 37.17 | 49.96 +/- 37.66 | -16.90 [-40.85, 7.06] | -0.44 | 0.164 | - |
| E8_one_sided vs C0, low_friction | 3.44 +/- 6.08 | 23.21 +/- 12.57 | -19.76 [-26.17, -13.36] | -1.96 | 1e-06 | - |
| E8_one_sided vs C0, push_x1.5 | 42.04 +/- 32.77 | 49.96 +/- 37.66 | -7.93 [-30.54, 14.69] | -0.22 | 0.478 | - |
| E8_swing_only vs C0, low_friction | 31.52 +/- 21.22 | 23.21 +/- 12.57 | 8.31 [-2.94, 19.56] | 0.47 | 0.14 | - |
| E8_swing_only vs C0, push_x1.5 | 80.76 +/- 23.34 | 49.96 +/- 37.66 | 30.80 [10.61, 50.98] | 0.96 | 0.00385 | - |
| E8_one_sided vs E8_swing_only, low_friction | 3.44 +/- 6.08 | 31.52 +/- 21.22 | -28.07 [-38.31, -17.84] | -1.76 | 1e-06 | - |

## Descriptive

| Group | Condition | n | Falls mean +/- SD | Tracking mean +/- SD (m/s) |
| --- | --- | --- | --- | --- |
| V3 | low_friction | 20 | 4.44 +/- 7.10 | 0.0676 +/- 0.0390 |
| V3 | nominal | 20 | 0.00 +/- 0.00 | 0.0309 +/- 0.0031 |
| V3 | push_x1.5 | 20 | 43.41 +/- 34.80 | 0.2620 +/- 0.0365 |
| C0 | low_friction | 20 | 23.21 +/- 12.57 | 0.0755 +/- 0.0444 |
| C0 | nominal | 20 | 0.00 +/- 0.00 | 0.0339 +/- 0.0028 |
| C0 | push_x1.5 | 20 | 49.96 +/- 37.66 | 0.3230 +/- 0.0454 |
| E8_same_sign | low_friction | 20 | 5.01 +/- 6.15 | 0.0521 +/- 0.0118 |
| E8_same_sign | nominal | 20 | 0.00 +/- 0.00 | 0.0366 +/- 0.0031 |
| E8_same_sign | push_x1.5 | 20 | 48.06 +/- 35.36 | 0.2476 +/- 0.0263 |
| E8_reversed | low_friction | 20 | 23.07 +/- 15.30 | 0.1418 +/- 0.1770 |
| E8_reversed | nominal | 20 | 0.00 +/- 0.00 | 0.0362 +/- 0.0014 |
| E8_reversed | push_x1.5 | 20 | 33.07 +/- 37.17 | 0.3075 +/- 0.0493 |
| E8_one_sided | low_friction | 20 | 3.44 +/- 6.08 | 0.0467 +/- 0.0075 |
| E8_one_sided | nominal | 20 | 0.00 +/- 0.00 | 0.0370 +/- 0.0038 |
| E8_one_sided | push_x1.5 | 20 | 42.04 +/- 32.77 | 0.2222 +/- 0.0359 |
| E8_swing_only | low_friction | 20 | 31.52 +/- 21.22 | 0.1382 +/- 0.1641 |
| E8_swing_only | nominal | 20 | 0.01 +/- 0.04 | 0.0346 +/- 0.0024 |
| E8_swing_only | push_x1.5 | 20 | 80.76 +/- 23.34 | 0.3814 +/- 0.0478 |

## Per-seed falls/100 episodes (low_friction / push_x1.5)

| Seed | E8_same_sign | E8_reversed | E8_one_sided | E8_swing_only |
| --- | --- | --- | --- | --- |
| 201 | 2.85 / 58.10 | 12.48 / 0.00 | 10.33 / 78.79 | 23.01 / 0.00 |
| 202 | 1.54 / 43.36 | 34.11 / 84.90 | 0.00 / 56.16 | 2.29 / 90.79 |
| 203 | 0.39 / 72.63 | 58.24 / 2.66 | 0.97 / 78.30 | 32.63 / 71.20 |
| 204 | 0.19 / 22.54 | 2.48 / 56.24 | 0.19 / 19.12 | 40.26 / 92.16 |
| 205 | 1.16 / 0.00 | 39.34 / 0.00 | 0.19 / 0.00 | 35.03 / 34.94 |
| 206 | 15.37 / 73.92 | 18.86 / 0.00 | 5.36 / 0.00 | 54.04 / 93.24 |
| 207 | 7.91 / 0.58 | 42.67 / 0.00 | 8.90 / 2.66 | 23.12 / 89.51 |
| 208 | 8.24 / 80.05 | 34.61 / 0.00 | 23.81 / 49.51 | 24.59 / 92.46 |
| 209 | 0.19 / 0.39 | 13.22 / 0.00 | 3.21 / 59.56 | 52.98 / 90.11 |
| 210 | 0.78 / 0.00 | 34.78 / 63.69 | 0.78 / 0.58 | 53.50 / 90.39 |
| 211 | 0.58 / 0.00 | 19.24 / 70.71 | 12.03 / 82.85 | 6.23 / 90.28 |
| 212 | 0.00 / 78.91 | 35.60 / 0.00 | 0.58 / 72.23 | 2.48 / 91.95 |
| 213 | 6.40 / 69.76 | 12.48 / 78.67 | 0.58 / 36.40 | 24.59 / 80.32 |
| 214 | 11.57 / 0.00 | 3.94 / 4.83 | 0.00 / 0.00 | 19.75 / 88.41 |
| 215 | 1.54 / 83.18 | 17.55 / 75.01 | 0.39 / 72.08 | 13.51 / 91.23 |
| 216 | 13.95 / 84.58 | 5.01 / 0.00 | 0.19 / 84.44 | 18.21 / 90.47 |
| 217 | 2.48 / 72.23 | 10.49 / 70.81 | 0.78 / 0.00 | 27.99 / 69.11 |
| 218 | 21.35 / 84.33 | 37.10 / 74.67 | 0.39 / 30.53 | 39.91 / 90.58 |
| 219 | 1.35 / 78.46 | 11.72 / 79.13 | 0.00 / 71.33 | 45.30 / 91.29 |
| 220 | 2.29 / 58.14 | 17.55 / 0.00 | 0.19 / 46.16 | 90.90 / 86.70 |
