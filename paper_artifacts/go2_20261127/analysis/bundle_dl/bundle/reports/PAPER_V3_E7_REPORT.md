# paper_v3 E7: mechanism and cost (descriptive)

## Fall causes (sum over seeds; categories may overlap: termination_reason_counts_overlap)

| Group | Condition | Falls | Roll (neg+pos) | Pitch | Base contact | Other | Roll share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V3 | low_friction | 543 | 532 | 0 | 11 | 0 | 98% |
| V3 | push_x1.5 | 17399 | 16798 | 445 | 197 | 0 | 97% |
| C0 | low_friction | 3449 | 1749 | 1 | 1706 | 0 | 51% |
| C0 | push_x1.5 | 27811 | 25671 | 906 | 1321 | 0 | 92% |
| P0 | low_friction | 8843 | 7686 | 6 | 1151 | 0 | 87% |
| P0 | push_x1.5 | 18594 | 16620 | 865 | 1228 | 0 | 89% |
| C0_pose_1x | low_friction | 4338 | 2667 | 10 | 1665 | 0 | 61% |
| C0_pose_1x | push_x1.5 | 37704 | 34984 | 853 | 2044 | 0 | 93% |

## Training wall-clock (stage 2, 3000 iterations, 4096 envs; shared GPUs, so indicative only)

| Variant | n | Mean active hours | SD |
| --- | --- | --- | --- |
| C0_cooperative | 20 | 1.69 | 1.19 |
| P0_default | 12 | 1.47 | 0.67 |
| V3_wide_angvel_kappa | 20 | 1.51 | 0.53 |

## Policy size and CPU inference cost (model_3000.pt, actor tensors only)

| Group | Actor parameters | Checkpoint keys with 'actor' |
| --- | --- | --- |
| V3 | 387864 | 16 |
| C0 | 387864 | 16 |
| P0 | 387864 | 16 |

All three use identical network architectures (frozen config); the zero-sum allocation only changes training rewards, so deployment-time inference cost is identical to the cooperative MAPPO baseline.

## q_t statistics during training (q_distribution_summary.json, mean over seeds)

| Group | clip fraction | strict clip fraction |
| --- | --- | --- |
| V3 | 0 | 0 |
| C0 | 0 | 0 |
| P0 | 0 | 0 |
| C0_pose_1x | 0 | 0 |
