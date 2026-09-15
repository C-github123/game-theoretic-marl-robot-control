Under the analytic-KL controller, Ours achieved lower mean tracking error in nominal, low-friction, and command-change evaluation: 0.033814 ± 0.001167, 0.033223 ± 0.001513, and 0.054986 ± 0.001784, compared with 0.045502 ± 0.009388, 0.047095 ± 0.010329, and 0.065712 ± 0.006117 for MASQ-style, respectively. Conversely, MASQ-style had lower push tracking error (0.160382 ± 0.015896 versus 0.185988 ± 0.015316). Ours had lower foot slip in all four scenarios, whereas MASQ-style had lower projected-gravity-x RMS in all four. No falls were observed for Ours within the evaluated windows. MASQ-style retained 22, 97, 22, and 96 falls in nominal, low-friction, push, and command-change evaluation, respectively, all from training seed 2 and the same two environment IDs. These repeated events represent concentrated residual failure trajectories, not independent failed initial conditions. Push recovery succeeded in 21,503/21,504 events for MASQ-style and 21,504/21,504 for Ours, with success-conditioned times of 0.284745 ± 0.010443 s and 0.294020 ± 0.031282 s. The one-event difference does not establish a strong statistical advantage. These results show metric-dependent trade-offs rather than uniform dominance.

| group | scenario | tracking_error | foot_slip | projected_gravity_x_rms | fall_event_frequency_percent | fallen_environment_percent |
| --- | --- | --- | --- | --- | --- | --- |
| MASQ-K | nominal | 0.045502 ± 0.009388 | 0.032637 ± 0.003243 | 0.011800 ± 0.004366 | 0.000955 ± 0.001654 | 0.130208 ± 0.225527 |
| MASQ-K | low_friction | 0.047095 ± 0.010329 | 0.038020 ± 0.004444 | 0.012441 ± 0.005323 | 0.004210 ± 0.007292 | 0.130208 ± 0.225527 |
| MASQ-K | push_disturbance | 0.160382 ± 0.015896 | 0.079525 ± 0.001520 | 0.044627 ± 0.009625 | 0.000955 ± 0.001654 | 0.130208 ± 0.225527 |
| MASQ-K | command_change | 0.065712 ± 0.006117 | 0.033600 ± 0.002228 | 0.012699 ± 0.004984 | 0.004167 ± 0.007217 | 0.130208 ± 0.225527 |
| Ours-K | nominal | 0.033814 ± 0.001167 | 0.029644 ± 0.002701 | 0.019616 ± 0.002324 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Ours-K | low_friction | 0.033223 ± 0.001513 | 0.031041 ± 0.003388 | 0.019747 ± 0.002353 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Ours-K | push_disturbance | 0.185988 ± 0.015316 | 0.064622 ± 0.009066 | 0.050733 ± 0.008502 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Ours-K | command_change | 0.054986 ± 0.001784 | 0.028955 ± 0.002621 | 0.019293 ± 0.002470 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |

Absolute and relative differences (Ours minus MASQ; percentages use percentage-point differences):

| comparison | from_group | to_group | scenario | metric | from_mean | from_sample_sd | to_mean | to_sample_sd | difference_to_minus_from | difference_unit | relative_difference_percent | relative_difference_note | n_training_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D | MASQ-K | Ours-K | nominal | tracking_error | 0.045502 | 0.009388 | 0.033814 | 0.001167 | -0.011688 | original metric units | -25.687314 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | nominal | foot_slip | 0.032637 | 0.003243 | 0.029644 | 0.002701 | -0.002992 | original metric units | -9.168490 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | nominal | projected_gravity_x_rms | 0.011800 | 0.004366 | 0.019616 | 0.002324 | 0.007816 | original metric units | 66.236409 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | nominal | fall_event_frequency_percent | 0.000955 | 0.001654 | 0.000000 | 0.000000 | -0.000955 | percentage points | — | omitted for percentage metrics or zero denominator | 3 |
| D | MASQ-K | Ours-K | nominal | fallen_environment_percent | 0.130208 | 0.225527 | 0.000000 | 0.000000 | -0.130208 | percentage points | — | omitted for percentage metrics or zero denominator | 3 |
| D | MASQ-K | Ours-K | nominal | observed_length_steps | 1479.400749 | 35.678949 | 1500.000000 | 0.000000 | 20.599251 | original metric units | 1.392405 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | low_friction | tracking_error | 0.047095 | 0.010329 | 0.033223 | 0.001513 | -0.013871 | original metric units | -29.454534 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | low_friction | foot_slip | 0.038020 | 0.004444 | 0.031041 | 0.003388 | -0.006979 | original metric units | -18.357263 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | low_friction | projected_gravity_x_rms | 0.012441 | 0.005323 | 0.019747 | 0.002353 | 0.007307 | original metric units | 58.730999 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | low_friction | fall_event_frequency_percent | 0.004210 | 0.007292 | 0.000000 | 0.000000 | -0.004210 | percentage points | — | omitted for percentage metrics or zero denominator | 3 |
| D | MASQ-K | Ours-K | low_friction | fallen_environment_percent | 0.130208 | 0.225527 | 0.000000 | 0.000000 | -0.130208 | percentage points | — | omitted for percentage metrics or zero denominator | 3 |
| D | MASQ-K | Ours-K | low_friction | observed_length_steps | 1420.361248 | 137.938365 | 1500.000000 | 0.000000 | 79.638752 | original metric units | 5.606936 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | push_disturbance | tracking_error | 0.160382 | 0.015896 | 0.185988 | 0.015316 | 0.025606 | original metric units | 15.965471 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | push_disturbance | foot_slip | 0.079525 | 0.001520 | 0.064622 | 0.009066 | -0.014902 | original metric units | -18.739267 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | push_disturbance | projected_gravity_x_rms | 0.044627 | 0.009625 | 0.050733 | 0.008502 | 0.006106 | original metric units | 13.682578 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | push_disturbance | fall_event_frequency_percent | 0.000955 | 0.001654 | 0.000000 | 0.000000 | -0.000955 | percentage points | — | omitted for percentage metrics or zero denominator | 3 |
| D | MASQ-K | Ours-K | push_disturbance | fallen_environment_percent | 0.130208 | 0.225527 | 0.000000 | 0.000000 | -0.130208 | percentage points | — | omitted for percentage metrics or zero denominator | 3 |
| D | MASQ-K | Ours-K | push_disturbance | observed_length_steps | 1479.400749 | 35.678949 | 1500.000000 | 0.000000 | 20.599251 | original metric units | 1.392405 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | command_change | tracking_error | 0.065712 | 0.006117 | 0.054986 | 0.001784 | -0.010726 | original metric units | -16.322593 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | command_change | foot_slip | 0.033600 | 0.002228 | 0.028955 | 0.002621 | -0.004645 | original metric units | -13.824500 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | command_change | projected_gravity_x_rms | 0.012699 | 0.004984 | 0.019293 | 0.002470 | 0.006594 | original metric units | 51.927969 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
| D | MASQ-K | Ours-K | command_change | fall_event_frequency_percent | 0.004167 | 0.007217 | 0.000000 | 0.000000 | -0.004167 | percentage points | — | omitted for percentage metrics or zero denominator | 3 |
| D | MASQ-K | Ours-K | command_change | fallen_environment_percent | 0.130208 | 0.225527 | 0.000000 | 0.000000 | -0.130208 | percentage points | — | omitted for percentage metrics or zero denominator | 3 |
| D | MASQ-K | Ours-K | command_change | observed_length_steps | 1421.052632 | 136.740853 | 1500.000000 | 0.000000 | 78.947368 | original metric units | 5.555556 | 100*(to-from)/from; descriptive group-mean comparison | 3 |
