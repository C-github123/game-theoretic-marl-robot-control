# paper_v3 E2 report: cooperative posture-shaping control

Preregistration SHA-256: `0393f1c4cd5a32ead8a1b449122bb46f6df0e5023b88b87ba1d1aca4f9acc83f`

Completed evaluations per group: C0/low_friction=20, C0/nominal=20, C0/push_x1.5=20, P1/low_friction=20, P1/nominal=20, P1/push_x1.5=20, P3/low_friction=10, P3/nominal=10, P3/push_x1.5=10, V3/low_friction=20, V3/nominal=20, V3/push_x1.5=20

Two-sided Monte Carlo permutation tests (B=1,000,000, rng 20261122 reset per test), Welch 95% CI, Hedges g;
difference = first group minus second. Endpoint falls/100 episodes.

| Test | Condition | First mean+/-SD | Second mean+/-SD | Diff [95% CI] | Hedges g | raw p | Supported |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H4 (primary) V3 vs C0_pose_1x | low_friction | 4.44 +/- 7.1 | 26 +/- 16.6 | -21.5 [-29.8, -13.2] | g=-1.65 | 6e-06 | True |
| H5 (secondary) V3 vs C0_pose_1x | push_x1.5 | 43.4 +/- 34.8 | 54 +/- 39.3 | -10.6 [-34.3, 13.2] | g=-0.279 | 0.371 | False |

## Exploratory (descriptive + raw p; no claims)

| C0_pose_1x vs C0 | low_friction | 26 +/- 16.6 | 23.2 +/- 12.6 | 2.75 [-6.71, 12.2] | g=0.183 | 0.556 | - |
| C0_pose_1x vs C0 | push_x1.5 | 54 +/- 39.3 | 50 +/- 37.7 | 4.01 [-20.6, 28.6] | g=0.102 | 0.74 | - |
| V3 (201-210) vs C0_pose_3x | low_friction | 6.71 +/- 9.14 | 38.1 +/- 21.3 | -31.4 [-47.3, -15.5] | g=-1.84 | 0.000456 | - |
| V3 (all 20) vs C0_pose_3x | low_friction | 4.44 +/- 7.1 | 38.1 +/- 21.3 | -33.7 [-49.1, -18.3] | g=-2.45 | 3e-06 | - |
| V3 (201-210) vs C0_pose_3x | push_x1.5 | 43.1 +/- 35 | 48.7 +/- 40.9 | -5.57 [-41.4, 30.3] | g=-0.14 | 0.748 | - |
| V3 (all 20) vs C0_pose_3x | push_x1.5 | 43.4 +/- 34.8 | 48.7 +/- 40.9 | -5.26 [-37.3, 26.8] | g=-0.139 | 0.713 | - |

## Descriptive (falls/100ep, tracking m/s)

| Group | Condition | n | Falls mean +/- SD | Tracking mean +/- SD |
| --- | --- | --- | --- | --- |
| V3 | low_friction | 20 | 4.44 +/- 7.1 | 0.0676 +/- 0.039 |
| V3 | nominal | 20 | 0 +/- 0 | 0.0309 +/- 0.00314 |
| V3 | push_x1.5 | 20 | 43.4 +/- 34.8 | 0.262 +/- 0.0365 |
| C0_cooperative | low_friction | 20 | 23.2 +/- 12.6 | 0.0755 +/- 0.0444 |
| C0_cooperative | nominal | 20 | 0 +/- 0 | 0.0339 +/- 0.00279 |
| C0_cooperative | push_x1.5 | 20 | 50 +/- 37.7 | 0.323 +/- 0.0454 |
| C0_pose_1x | low_friction | 20 | 26 +/- 16.6 | 0.109 +/- 0.0441 |
| C0_pose_1x | nominal | 20 | 0 +/- 0 | 0.0362 +/- 0.0027 |
| C0_pose_1x | push_x1.5 | 20 | 54 +/- 39.3 | 0.314 +/- 0.068 |
| C0_pose_3x | low_friction | 10 | 38.1 +/- 21.3 | 0.113 +/- 0.0729 |
| C0_pose_3x | nominal | 10 | 0.0195 +/- 0.0616 | 0.0364 +/- 0.00252 |
| C0_pose_3x | push_x1.5 | 10 | 48.7 +/- 40.9 | 0.309 +/- 0.0643 |

## Per-seed C0_pose_1x falls/100ep

| Seed | low_friction | nominal | push_x1.5 |
| --- | --- | --- | --- |
| 201 | 1.916 | 0 | 22.07 |
| 202 | 27.79 | 0 | 0 |
| 203 | 29.77 | 0 | 86.5 |
| 204 | 55.24 | 0 | 3.214 |
| 205 | 14.09 | 0 | 92.19 |
| 206 | 28.29 | 0 | 77.53 |
| 207 | 27.38 | 0 | 89.9 |
| 208 | 37.79 | 0 | 80.68 |
| 209 | 46.78 | 0 | 0 |
| 210 | 21.47 | 0 | 0 |
| 211 | 39.69 | 0 | 0 |
| 212 | 2.103 | 0 | 83.55 |
| 213 | 20.87 | 0 | 0 |
| 214 | 18.47 | 0 | 88.64 |
| 215 | 50.1 | 0 | 47.59 |
| 216 | 19.87 | 0 | 72.11 |
| 217 | 26.12 | 0 | 89.31 |
| 218 | 0.3891 | 0 | 80.09 |
| 219 | 3.759 | 0 | 84.38 |
| 220 | 47.27 | 0 | 81.56 |
