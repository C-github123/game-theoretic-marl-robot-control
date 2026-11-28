# Paper v3 (EAAI) supplementary experiments: preregistration

Registered 2026-11-25 (Asia/Shanghai) BEFORE any paper_v3 training or evaluation. Author: operator (Claude Code) on the user's instruction of 2026-11-25 10:55 (see USER_REQUEST_20261125.md). Codex was unavailable (account bootstrap failure), so the operator implements this plan directly.

Frozen training code hash: 2faa248cac85c99cd1ad904def46088c5ac62194fe59548a413534e2b81cfcf2 (snapshot _control/20261113_coefficient_fix). Stage 2 preregistration SHA-256: 6e96e8e8e58c799c6ae32945d831a1991a6a66286fad4acc83370dcacceeb950. Stage 2 report already known (H1, H3 supported; H2 not supported); nothing below changes or re-tests stage 2 hypotheses.

All runs: analytic_kl_v1 protocol, 3000 iterations, 4096 envs, identical networks/PPO/normalizers/schedules/domain randomization; reward overlays only via rewards_mappo keys (plus the C0_pose term defined below). No outcome-based exclusion, tuning, checkpoint selection, interim testing or optional stopping. Final model_3000.pt only. A crashed run is retried (same seed, from scratch) up to 2 times; persistent failures are reported as missing. All outcomes are reported regardless of direction or significance.

Statistics (unless stated): confirm_lowfric_v1 implementation. Training seed = unit. Two-sided Monte Carlo permutation test of mean difference, B=1,000,000, numpy default_rng(20261122) reset per test, p=(b+1)/(B+1); Welch 95% CI; Hedges g. Difference = V3 minus comparator. "Supported" requires p<0.05 (after the stated Holm adjustment) AND negative difference. Endpoint = 100*falls/episodes (time-limit endings are not falls). Evaluation (unless stated) = stage 2 evaluator: eval seed 1, 512 envs, 1500 steps, command protocol v3, conditions low_friction (ground and all robot shapes 0.30), nominal, push_x1.5 (supplement inject_push, vx +/-1.8, vy +/-0.9 m/s).

## Variants (rewards_mappo overlays)
- V3 = {sigma_rp 0.4, w_pose_angvel 0.25, kappa 0.5}, proposed_zero_sum (stage 2 selected method).
- C0_pose_m (cooperative method; q_stance_coef = q_swing_coef = 0 unchanged) with overlay {sigma_rp 0.4, w_pose_angvel 0.25, kappa 0.5} (these keys only affect q_t, which C0 does not allocate) PLUS a cooperative posture term added identically to BOTH role rewards each step:
  p_t = clamp(m * s(it) * kappa * S_pose_bar_t, -m*q_clip, +m*q_clip),
  where S_pose_bar_t is the environment's own running-normalized S_pose (pose_rms, same formula/params as V3), s(it) is the environment's zero-sum schedule scale (adv_q_scale 0.0015 with the same 80->140 iteration warmup/ramp), kappa 0.5, q_clip 0.03. With m=1 this is exactly the posture component that V3's zero-sum allocation gives to the swing role, but given cooperatively (same sign) to both roles; it does not use the progress score. Implemented as a default-off runtime wrapper in the paper_v3 launcher; the frozen source is not edited.
- Ablations (proposed_zero_sum): A_sigma = V3 with sigma_rp 0.2; A_angvel = V3 with w_pose_angvel 0.0; A_kappa = V3 with kappa 0.2 (P0/default value).
- Sensitivity (proposed_zero_sum): S_sig03 = V3 with sigma_rp 0.3; S_sig05 = V3 with sigma_rp 0.5; S_k03 = V3 with kappa 0.3; S_k07 = V3 with kappa 0.7.

## E2 (most important; confirmatory) - cooperative posture-shaping control
Runs: C0_pose_1x seeds 201-220 (n=20); C0_pose_3x seeds 201-210 (n=10, exploratory). V3 values = existing stage 2 runs, seeds 201-220 (identical evaluator).
- H4 (primary): V3 has fewer low_friction falls/100ep than C0_pose_1x (20 vs 20). Raw p, alpha 0.05.
- H5 (secondary): V3 has fewer push_x1.5 falls/100ep than C0_pose_1x. Reported with raw p; not used for claims unless p<0.05.
- Exploratory: C0_pose_3x vs V3 (V3 seeds 201-210 and all 20) and C0_pose_1x vs C0 (stage 2 C0 seeds 201-220), all conditions, descriptive + raw p.

## E1 - V3 in the original 8-method benchmark (exploratory/secondary)
Runs: V3 seeds 1-8 (seeds never used for V3 selection). Evaluate with the exact main evaluation protocol and the supplement protocol already applied to the 8 existing methods (same scenarios, push levels, eval seeds, checkpoint 3000), reusing their evaluation/analysis code with V3 added as a method. Primary display: V3 vs each of the 8 methods on every metric of the main table, Holm-adjusted within the V3 comparison family, same test as the main evaluation analysis. The old proposed method (P0 equivalent) stays in the table.

## E3 - friction sweep (exploratory)
Evaluate all 52 stage 2 checkpoints (V3, C0 seeds 201-220; P0 201-212) at ground/robot friction mu in {0.15, 0.20, 0.25, 0.40, 0.50, 0.60}; mu=0.30 reuses the stage 2 low_friction result; nominal reuses stage 2 nominal. Same evaluator otherwise, with only the asserted friction value changed. Report falls/100ep curves; per-mu V3 vs C0 and V3 vs P0 tests, Holm over the 12 tests.

## E4 - ablation and sensitivity (exploratory)
Ablations A_sigma, A_angvel, A_kappa: seeds 201-210 (n=10 each). Sensitivity S_sig03, S_sig05, S_k03, S_k07: seeds 201-205 (n=5 each). Evaluate low_friction, nominal, push_x1.5. Compare each to V3 on the same seeds; Holm within the 3 ablation low_friction tests; sensitivity descriptive with raw p.

## E5 - MuJoCo sim-to-sim (exploratory, descriptive)
Transfer final policies (V3, C0, P0 from stage 2; PPO from the unified retrain) into MuJoCo (Unitree Go2 model, unitree_rl_gym deploy_mujoco adapted to the two-role MAPPO policy), at nominal friction and mu=0.30; fixed command schedule; report falls and tracking per seed. Seeds/episodes to be fixed before running and recorded in DEVIATIONS.md; no statistical claims beyond descriptive + raw p.

## E6 - additional robustness conditions (exploratory)
Evaluate stage 2 checkpoints (and E1 checkpoints where applicable): base payload +1 kg and +2 kg; motor strength x0.8 (torque scaling); slippery patches (mu 0.15 patches over part of the terrain if supported by the terrain implementation; otherwise replaced by a per-episode ground friction draw from U(0.15, 0.30), recorded as a deviation). Holm over V3 vs C0 tests per condition family.

## E7 - mechanism and cost (descriptive)
From existing logs/models: low-friction roll-angle distributions and fall-cause breakdown, q_t time course, role reward allocation, training wall-clock and inference cost.

## Resources
GPUs 0,1,3,4 only, at most 4 concurrent jobs, one per card, admission requires >20 GiB free and utilization <30%; never GPUs 2,5,6,7 or other users' processes; /data guard 10 GiB. Storage: /data/xiuze_xia/jingwen/paper_v3_runs. Existing _method_v2 files and results are not modified.
