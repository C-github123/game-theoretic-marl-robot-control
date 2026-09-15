| group | scenario | metric | mean | sample_sd | n_training_seeds | sum_across_seeds | event_denominator_per_seed | event_denominator_three_seeds | definition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MASQ-L | push_disturbance | recovery_time_success_mean_seconds | 0.479678 | 0.088238 | 3 | — | 7168 | 21504 | success-conditioned time |
| MASQ-L | push_disturbance | recovery_success_count | 5008.000000 | 3724.782812 | 3 | 15024.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| MASQ-L | push_disturbance | recovery_failure_count | 2160.000000 | 3724.782812 | 3 | 6480.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| MASQ-L | push_disturbance | recovery_censored_count | 0.000000 | 0.000000 | 3 | 0.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| MASQ-L | command_change | post_switch_tracking_error | 0.190161 | 0.109487 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-L | command_change | actual_window_mean_steps | 20.567259 | 7.677732 | 3 | — | 14848 | 44544 | mean actual observations per switch; target 25 |
| MASQ-L | command_change | actual_window_min_steps | 17.000000 | 13.856406 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-L | command_change | actual_window_max_steps | 25.000000 | 0.000000 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-L | command_change | partial_window_events | 4946.666667 | 8567.877995 | 3 | 14840.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-L | command_change | conditional_first_threshold_entry_seconds | 0.030169 | 0.008525 | 3 | — | 14848 | 44544 | success-conditioned time |
| MASQ-L | command_change | settling_success_count | 9898.333333 | 8571.342155 | 3 | 29695.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-L | command_change | settling_excluded_count | 4949.333333 | 8571.630786 | 3 | 14848.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-L | command_change | settling_censored_count | 0.333333 | 0.577350 | 3 | 1.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-K | push_disturbance | recovery_time_success_mean_seconds | 0.284745 | 0.010443 | 3 | — | 7168 | 21504 | success-conditioned time |
| MASQ-K | push_disturbance | recovery_success_count | 7167.666667 | 0.577350 | 3 | 21503.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| MASQ-K | push_disturbance | recovery_failure_count | 0.333333 | 0.577350 | 3 | 1.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| MASQ-K | push_disturbance | recovery_censored_count | 0.000000 | 0.000000 | 3 | 0.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| MASQ-K | command_change | post_switch_tracking_error | 0.083283 | 0.005209 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-K | command_change | actual_window_mean_steps | 24.993130 | 0.011899 | 3 | — | 14848 | 44544 | mean actual observations per switch; target 25 |
| MASQ-K | command_change | actual_window_min_steps | 17.000000 | 13.856406 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-K | command_change | actual_window_max_steps | 25.000000 | 0.000000 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-K | command_change | partial_window_events | 4.666667 | 8.082904 | 3 | 14.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-K | command_change | conditional_first_threshold_entry_seconds | 0.066049 | 0.039124 | 3 | — | 14848 | 44544 | success-conditioned time |
| MASQ-K | command_change | settling_success_count | 14843.333333 | 8.082904 | 3 | 44530.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-K | command_change | settling_excluded_count | 4.666667 | 8.082904 | 3 | 14.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| MASQ-K | command_change | settling_censored_count | 0.000000 | 0.000000 | 3 | 0.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-L | push_disturbance | recovery_time_success_mean_seconds | 0.435057 | 0.025855 | 3 | — | 7168 | 21504 | success-conditioned time |
| Ours-L | push_disturbance | recovery_success_count | 6855.000000 | 119.411055 | 3 | 20565.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| Ours-L | push_disturbance | recovery_failure_count | 313.000000 | 119.411055 | 3 | 939.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| Ours-L | push_disturbance | recovery_censored_count | 0.000000 | 0.000000 | 3 | 0.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| Ours-L | command_change | post_switch_tracking_error | 0.083553 | 0.002582 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-L | command_change | actual_window_mean_steps | 25.000000 | 0.000000 | 3 | — | 14848 | 44544 | mean actual observations per switch; target 25 |
| Ours-L | command_change | actual_window_min_steps | 25.000000 | 0.000000 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-L | command_change | actual_window_max_steps | 25.000000 | 0.000000 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-L | command_change | partial_window_events | 0.000000 | 0.000000 | 3 | 0.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-L | command_change | conditional_first_threshold_entry_seconds | 0.049681 | 0.005995 | 3 | — | 14848 | 44544 | success-conditioned time |
| Ours-L | command_change | settling_success_count | 14848.000000 | 0.000000 | 3 | 44544.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-L | command_change | settling_excluded_count | 0.000000 | 0.000000 | 3 | 0.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-L | command_change | settling_censored_count | 0.000000 | 0.000000 | 3 | 0.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-K | push_disturbance | recovery_time_success_mean_seconds | 0.294020 | 0.031282 | 3 | — | 7168 | 21504 | success-conditioned time |
| Ours-K | push_disturbance | recovery_success_count | 7168.000000 | 0.000000 | 3 | 21504.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| Ours-K | push_disturbance | recovery_failure_count | 0.000000 | 0.000000 | 3 | 0.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| Ours-K | push_disturbance | recovery_censored_count | 0.000000 | 0.000000 | 3 | 0.000000 | 7168 | 21504 | frozen v2/command-change-v3 definition |
| Ours-K | command_change | post_switch_tracking_error | 0.074073 | 0.002724 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-K | command_change | actual_window_mean_steps | 25.000000 | 0.000000 | 3 | — | 14848 | 44544 | mean actual observations per switch; target 25 |
| Ours-K | command_change | actual_window_min_steps | 25.000000 | 0.000000 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-K | command_change | actual_window_max_steps | 25.000000 | 0.000000 | 3 | — | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-K | command_change | partial_window_events | 0.000000 | 0.000000 | 3 | 0.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-K | command_change | conditional_first_threshold_entry_seconds | 0.040690 | 0.001195 | 3 | — | 14848 | 44544 | success-conditioned time |
| Ours-K | command_change | settling_success_count | 14848.000000 | 0.000000 | 3 | 44544.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-K | command_change | settling_excluded_count | 0.000000 | 0.000000 | 3 | 0.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
| Ours-K | command_change | settling_censored_count | 0.000000 | 0.000000 | 3 | 0.000000 | 14848 | 44544 | frozen v2/command-change-v3 definition |
