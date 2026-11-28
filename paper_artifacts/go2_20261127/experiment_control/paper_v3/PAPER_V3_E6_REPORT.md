# paper_v3 E6 robustness conditions (exploratory)

Falls/100ep mean +/- SD; tracking (m/s) mean. nominal/low_friction = stage 2 (reference).

| Condition | V3 falls | C0 falls | P0 falls | V3 track | C0 track | P0 track |
| --- | --- | --- | --- | --- | --- | --- |
| nominal | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.0309 | 0.0339 | 0.0324 |
| low_friction | 4.44 +/- 7.10 | 23.21 +/- 12.57 | 30.94 +/- 28.46 | 0.0676 | 0.0755 | 0.1221 |
| payload_1kg | 0.00 +/- 0.00 | 0.01 +/- 0.04 | 0.00 +/- 0.00 | 0.0269 | 0.0336 | 0.0294 |
| payload_2kg | 0.00 +/- 0.00 | 0.07 +/- 0.22 | 0.00 +/- 0.00 | 0.0241 | 0.0382 | 0.0289 |
| motor_0.8 | 0.01 +/- 0.04 | 18.65 +/- 31.09 | 0.02 +/- 0.06 | 0.0378 | 0.1015 | 0.0405 |
| slippery | 26.31 +/- 28.46 | 81.57 +/- 17.88 | 80.77 +/- 16.69 | 0.2487 | 0.3950 | 0.4006 |

V3 minus comparator, falls/100ep (B=1e6, rng 20261122). Holm over 4 conditions for V3 vs C0; P0 raw only.

| Condition | Comparator | diff [95% CI] | g | raw p | Holm p |
| --- | --- | --- | --- | --- | --- |
| payload_1kg | C0_cooperative | -0.01 [-0.03, 0.01] | -0.31 | 1 | 1 |
| payload_2kg | C0_cooperative | -0.07 [-0.17, 0.04] | -0.43 | 0.231 | 0.461 |
| motor_0.8 | C0_cooperative | -18.64 [-33.19, -4.09] | -0.83 | 0.00736 | 0.0221 |
| slippery | C0_cooperative | -55.26 [-70.57, -39.95] | -2.28 | 1e-06 | 4e-06 |
| payload_1kg | P0_default | 0.00 [0.00, 0.00] | NA | 1 | - |
| payload_2kg | P0_default | 0.00 [0.00, 0.00] | NA | 1 | - |
| motor_0.8 | P0_default | -0.01 [-0.05, 0.03] | -0.13 | 1 | - |
| slippery | P0_default | -54.46 [-70.76, -38.15] | -2.14 | 1e-05 | - |
