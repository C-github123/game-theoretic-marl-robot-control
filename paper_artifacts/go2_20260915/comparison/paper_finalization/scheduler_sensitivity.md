Replacing the scheduler statistic affected both methods. MASQ-style seed 1 improved from nominal tracking error 0.354192 to 0.045169, and its 33,996 negative-roll termination events fell to zero in the corresponding formal evaluation. Ours' push fall counts changed from 377/180/413 to 0/0/0 across seeds 1/2/3. However, MASQ-style seed 2 had more total falls under the analytic controller, and seed 3's conditional command first-threshold-entry time increased from 0.024833 to 0.111218 s. Ours' projected-gravity-x RMS increased in nominal, low-friction, and command-change evaluation. The nominal tracking gap between methods decreased from 0.135086 to 0.011688, a descriptive reduction of 91.35%; this is not an estimate of the proportion of the method difference causally explained by the scheduler. Real minibatch logs demonstrate opposing decisions on the same batch and changed realized learning-rate trajectories. Shadow decisions describe the analytic run's current batch only and do not reconstruct unrecorded legacy training histories.

| group | scenario | tracking_error | foot_slip | projected_gravity_x_rms | fall_event_frequency_percent | fallen_environment_percent |
| --- | --- | --- | --- | --- | --- | --- |
| MASQ-L | nominal | 0.199887 ± 0.134819 | 0.136473 ± 0.153314 | 0.044880 ± 0.023499 | 1.475564 ± 2.555639 | 33.398438 ± 57.678728 |
| MASQ-L | low_friction | 0.203283 ± 0.131635 | 0.147554 ± 0.144154 | 0.045349 ± 0.024142 | 1.474436 ± 2.553798 | 33.333333 ± 57.735027 |
| MASQ-L | push_disturbance | 0.331058 ± 0.113138 | 0.203179 ± 0.139585 | 0.091005 ± 0.013363 | 1.449653 ± 2.508730 | 34.570312 ± 56.682703 |
| MASQ-L | command_change | 0.204065 ± 0.132025 | 0.136549 ± 0.152876 | 0.045154 ± 0.022789 | 1.474045 ± 2.553008 | 33.398438 ± 57.678728 |
| MASQ-K | nominal | 0.045502 ± 0.009388 | 0.032637 ± 0.003243 | 0.011800 ± 0.004366 | 0.000955 ± 0.001654 | 0.130208 ± 0.225527 |
| MASQ-K | low_friction | 0.047095 ± 0.010329 | 0.038020 ± 0.004444 | 0.012441 ± 0.005323 | 0.004210 ± 0.007292 | 0.130208 ± 0.225527 |
| MASQ-K | push_disturbance | 0.160382 ± 0.015896 | 0.079525 ± 0.001520 | 0.044627 ± 0.009625 | 0.000955 ± 0.001654 | 0.130208 ± 0.225527 |
| MASQ-K | command_change | 0.065712 ± 0.006117 | 0.033600 ± 0.002228 | 0.012699 ± 0.004984 | 0.004167 ± 0.007217 | 0.130208 ± 0.225527 |
| Ours-L | nominal | 0.064801 ± 0.004661 | 0.039901 ± 0.000850 | 0.013920 ± 0.002595 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Ours-L | low_friction | 0.064956 ± 0.005351 | 0.040208 ± 0.001243 | 0.013891 ± 0.002595 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Ours-L | push_disturbance | 0.208118 ± 0.010074 | 0.134424 ± 0.002275 | 0.068692 ± 0.001676 | 0.042101 ± 0.016332 | 58.854167 ± 21.397492 |
| Ours-L | command_change | 0.075379 ± 0.003573 | 0.040548 ± 0.000429 | 0.015066 ± 0.002200 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Ours-K | nominal | 0.033814 ± 0.001167 | 0.029644 ± 0.002701 | 0.019616 ± 0.002324 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Ours-K | low_friction | 0.033223 ± 0.001513 | 0.031041 ± 0.003388 | 0.019747 ± 0.002353 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Ours-K | push_disturbance | 0.185988 ± 0.015316 | 0.064622 ± 0.009066 | 0.050733 ± 0.008502 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Ours-K | command_change | 0.054986 ± 0.001784 | 0.028955 ± 0.002621 | 0.019293 ± 0.002470 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |

Actual analytic-run scheduler evidence; historical missing fields remain missing:

| method | seed | controller | recorded_minibatches | first_floor_after_schedule | first_departure_after_floor | fraction_updates_using_floor | fraction_schedule_outputs_at_floor | decision_disagreement_fraction | bounded_lr_output_disagreement_fraction | proxy_decrease_analytic_hold_or_increase_fraction | analytic_decrease_proxy_hold_or_increase_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| masq | 1 | analytic_kl_v1 | 60000 | {"iteration": 63, "epoch": 5, "minibatch_index": 4, "global_minibatch": 1260} | {"iteration": 64, "epoch": 1, "minibatch_index": 1, "global_minibatch": 1261} | 0.188550 | 0.188567 | 0.476833 | 0.470850 | 0.428317 | 0.000000 |
| masq | 1 | legacy_abs_logratio_v1 | 0 | unrecorded; first iteration end at floor | unrecorded | — | — | — | — | — | — |
| masq | 2 | analytic_kl_v1 | 60000 | {"iteration": 143, "epoch": 5, "minibatch_index": 4, "global_minibatch": 2860} | {"iteration": 144, "epoch": 1, "minibatch_index": 1, "global_minibatch": 2861} | 0.191150 | 0.191167 | 0.390817 | 0.388500 | 0.330050 | 0.000000 |
| masq | 2 | legacy_abs_logratio_v1 | 0 | unrecorded; first iteration end at floor | unrecorded | — | — | — | — | — | — |
| masq | 3 | analytic_kl_v1 | 60000 | {"iteration": 116, "epoch": 4, "minibatch_index": 2, "global_minibatch": 2314} | {"iteration": 117, "epoch": 1, "minibatch_index": 1, "global_minibatch": 2321} | 0.152767 | 0.152767 | 0.415533 | 0.414483 | 0.333683 | 0.000000 |
| masq | 3 | legacy_abs_logratio_v1 | 0 | unrecorded; first iteration end at floor | unrecorded | — | — | — | — | — | — |
| ours | 1 | analytic_kl_v1 | 60000 | {"iteration": 321, "epoch": 4, "minibatch_index": 4, "global_minibatch": 6416} | {"iteration": 322, "epoch": 1, "minibatch_index": 1, "global_minibatch": 6421} | 0.002517 | 0.002517 | 0.855683 | 0.855433 | 0.852933 | 0.000000 |
| ours | 1 | legacy_abs_logratio_v1 | 0 | unrecorded; first iteration end at floor | unrecorded | — | — | — | — | — | — |
| ours | 2 | analytic_kl_v1 | 60000 | {"iteration": 400, "epoch": 4, "minibatch_index": 4, "global_minibatch": 7996} | {"iteration": 401, "epoch": 1, "minibatch_index": 1, "global_minibatch": 8001} | 0.001283 | 0.001283 | 0.861150 | 0.860900 | 0.859367 | 0.000000 |
| ours | 2 | legacy_abs_logratio_v1 | 0 | unrecorded; first iteration end at floor | unrecorded | — | — | — | — | — | — |
| ours | 3 | analytic_kl_v1 | 60000 | {"iteration": 484, "epoch": 4, "minibatch_index": 4, "global_minibatch": 9676} | {"iteration": 485, "epoch": 1, "minibatch_index": 1, "global_minibatch": 9681} | 0.001450 | 0.001450 | 0.861733 | 0.861433 | 0.860033 | 0.000000 |
| ours | 3 | legacy_abs_logratio_v1 | 0 | unrecorded; first iteration end at floor | unrecorded | — | — | — | — | — | — |
