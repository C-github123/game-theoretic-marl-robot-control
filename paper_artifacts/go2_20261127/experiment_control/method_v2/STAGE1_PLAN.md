# Stage 1: S_pose method screening

Registered before any method_v2 training or evaluation. This file is immutable after its SHA-256 is recorded. Deviations are appended to DEVIATIONS.md, never incorporated into this file.

## Frozen training and variants

Frozen snapshot: runs/unified_retrain/_control/20261113_coefficient_fix/snapshot.
Frozen code SHA-256: 2faa248cac85c99cd1ad904def46088c5ac62194fe59548a413534e2b81cfcf2.
No snapshot source files are edited. The launcher widens the two seed guards in memory, then overlays only the registered rewards_mappo fields. The overlay, resolved configuration, launcher hash, and frozen code manifest are saved for each run.

| Variant | Base method | sigma_rp | w_pose_angvel | kappa | adv_q_scale | q_clip |
| --- | --- | --- | --- | --- | --- | --- |
| P0_default | proposed_zero_sum | 0.2 | 0 | 0.2 | 0.0015 | 0.03 |
| V1_wide | proposed_zero_sum | 0.4 | 0 | 0.2 | 0.0015 | 0.03 |
| V2_wide_angvel | proposed_zero_sum | 0.4 | 0.25 | 0.2 | 0.0015 | 0.03 |
| V3_wide_angvel_kappa | proposed_zero_sum | 0.4 | 0.25 | 0.5 | 0.0015 | 0.03 |
| V4_wide_angvel_scale | proposed_zero_sum | 0.4 | 0.25 | 0.2 | 0.006 | 0.03 |
| C0_cooperative | cooperative | 0.2 | 0 | 0.2 | 0.0015 | 0.03 |

C0 uses the frozen cooperative coefficients (q_stance_coef=q_swing_coef=0): no q_t is allocated to either role, while the identical role rewards remain enabled. An internally computed q_t is diagnostic only for C0.
The angle-velocity bandwidth is named sigma_omega, not sigma_angvel (the latter field was not found). Its actual value is 0.5 in both the frozen class default and the saved baseline configuration. It remains 0.5 in every variant. sigma_z=0.05, w_pose_orientation=w_pose_height=1.0 remain unchanged.

Seeds 101, 102, 103, 104; all six variants at each seed, 24 runs total. Order is seed-major, then the table order. Each run trains from scratch for 3000 iterations, 4096 environments, save_interval=500 and analytic_kl_v1. Learning rate, networks, PPO parameters, domain randomization, schedules, and all other settings are identical to frozen unified retraining. No run is excluded based on outcome.

## Evaluation

All 24 training runs must complete before stage 1 evaluation begins. Evaluate model_3000.pt with its own frozen normalizers using the existing confirm_lowfric_v1 frozen evaluator, 512 environments, 1500 steps, evaluation seed 1, command protocol v3. Disable random friction, random pushes and observation noise as in that evaluator.
Conditions: low_friction (ground and all robot collision shapes 0.30, runtime verified), nominal, push_x2.0. The stronger push reuses the inject_push implementation from runs/unified_retrain/_analysis/supplement/evaluate.py: alternating root velocity vx +/-2.4, vy +/-1.2 m/s every 2 seconds, preserving the original signs and writeback checks. Freeze and hash these evaluator inputs before training.
Falls/100 episodes = 100 * fall_event_count / episode_count; time-limit terminations are not falls. Nominal tracking error is velocity_tracking_error, the mean Euclidean xy velocity error in m/s over environments and evaluation steps.

## Selection fixed before outcomes

Unit of analysis is the training seed. Compute the mean nominal tracking error over four seeds for each variant. P0 through V4 are eligible only if this mean is <= 1.15 times the C0 mean.
For each seed, score = low_friction falls/100 episodes + push_x2.0 falls/100 episodes. Select the eligible variant with the smallest four-seed mean score, provided that score is strictly smaller than C0's four-seed mean score. Exact ties are resolved by table order P0, V1, V2, V3, V4.
If no eligible variant strictly improves on C0, report that stage 1 found no variant better than Cooperative and stop without stage 2. Missing runs or metrics do not count as zero and prevent selection until resolved; there is no selection on an incomplete subset.
STAGE1_REPORT.md reports every seed's raw falls, episode counts, tracking error, condition-specific falls rates, score, and variant means +/- sample SD. This is exploratory screening, n=4; no significance claim or inferential p-value is made. These seeds never enter stage 2 inference.

## q_t diagnostics

An observation-only launcher hook samples actual computed q_t and raw_q for all environments every 100 environment steps, without calling random generators or modifying rewards, tensors, normalizers, training state or schedules. Record signed/absolute moments, distribution histogram/quantiles, preclip scale, and the frozen clip indicator fraction. Preserve existing training q_t/abs(q_t)/clip summaries as well. Report warmup/ramp separately from the full-scale period. Verify V4's resolved/runtime adv_q_scale=0.006 and compare its preclip q with a same-trajectory counterfactual scale 0.0015 (factor four when nonzero); cross-policy empirical q_t distributions need not be exactly fourfold because policies and clipping can differ. These diagnostics do not enter selection.

## Resources, preservation and failures

Only physical GPUs 1 and 4 are authorized, one of our tasks per GPU. GPU 0 may be added only on a subsequent explicit user instruction; 2,3,5,6,7 are forbidden. Do not touch other users' processes or tmux codex3/codex4. First measure one complete run's memory and duration, then admit the remaining queue using available memory and utilization.
Training outputs: /data/xiuze_xia/jingwen/method_v2_runs/{variant}/seed_{n}/, accessed through dedicated symlinks under _method_v2. All training/evaluation caches and failure archives also use /data, never /data1. Pause our active processes and new launches if /data free space drops below 10 GiB; report the pause. No existing runs, checkpoints, results or reports are deleted or overwritten.
Infrastructure failure (OOM, disk, driver/node failure, external termination): preserve the whole failed attempt, restart from scratch once with identical seed/configuration, and append a timestamped DEVIATIONS.md entry. Other failures or a second failed attempt pause for diagnosis. Completed runs are always retained.

## Conditional stage 2

Only after a successful selection, write and hash a read-only STAGE2_PREREGISTRATION.md before its first training run. Selected variant and C0: fresh seeds 201-220, n=20 each. P0: seeds 201-212, n=12. Use unchanged selected configuration. H1 is selected minus C0 low_friction; H2 selected minus C0 push_x2.0; H3 selected minus P0 low_friction. Following the earlier validation analysis, H3 uses all 20 selected seeds versus 12 P0 seeds with unpaired label permutations. If P0 itself is selected, reuse its runs, declare H3 not applicable, and conservatively retain Holm family size 2 with H3 p=1; never count repeated identical policies as independent runs.
Two-sided Monte Carlo label permutation, 1,000,000 permutations, independent RNG reset to 20261122 for each hypothesis, p=(b+1)/(B+1), alpha=0.05, mean difference must be negative for support; H2/H3 Holm family size 2. Report Welch 95% CI, Hedges g and all per-seed values using the same implementation as confirm_lowfric_v1. No stage 2 evaluation before every stage 2 training run has completed. Report every result regardless of outcome.
