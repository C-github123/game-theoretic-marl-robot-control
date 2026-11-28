# Paper v3 E8: allocation sign structure at the selected configuration (preregistration addendum)

Registered 2026-11-27T15:36:25+08:00 (Asia/Shanghai) BEFORE any E8 training or evaluation, and AFTER the results of stage 2 (H1-H3) and of E1-E7 (including H4/H5) were known. Requested by the user on 2026-11-26 and confirmed on 2026-11-27. Author: operator (Claude Code). This addendum changes no earlier plan (PAPER_V3_PREREGISTRATION.md SHA-256 0393f1c4cd5a32ead8a1b449122bb46f6df0e5023b88b87ba1d1aca4f9acc83f).

## Motivation

H4 showed that giving the posture term cooperatively (same sign) to both roles does not reproduce the low-friction benefit of the selected configuration. H4 does not test whether the antisymmetric form (+q_t to stance, -q_t to swing) is needed, because that control changes the content of the term as well as its sign structure. In the eight-seed benchmark, which used the INITIAL auxiliary configuration, the one-sided allocation had the lowest mean low-friction fall rate (5.36 falls/100 episodes) against 7.72 for the zero-sum allocation and 11.18 for the same-sign allocation; none of these differences was significant. A review of an earlier version of the paper also asked for role-asymmetric allocations that are not strictly complementary, in order to isolate the value of the zero-sum structure. E8 compares four other coefficient pairs with the antisymmetric pair at the SELECTED configuration, with 20 seeds per variant.

## Design

All variants use the reward form of the frozen code,
r_stance = R_D + C_stance + a*q_t, r_swing = R_D + C_swing + b*q_t, with (a, b) = (q_stance_coef, q_swing_coef).

- E8_same_sign: frozen method `same_sign`, (a, b) = (1.0, 1.0)
- E8_reversed:  frozen method `reversed`,  (a, b) = (-1.0, 1.0)
- E8_one_sided: frozen method `one_sided`, (a, b) = (2.0, 0.0) (auxiliary term to the stance role only)
- E8_swing_only: (a, b) = (0.0, -2.0) (auxiliary term to the swing role only). This pair is not a frozen method. It is obtained by running the frozen method `cooperative` after replacing, in memory and for that process only, the entry of `cooperative` in the frozen COEFFICIENTS table by (0.0, -2.0). No source file is edited. As a consequence the frozen build_config writes (0.0, -2.0) into the resolved configuration, and the frozen startup check and the frozen per-iteration allocation guard verify the realized allocation against (0.0, -2.0). The run metadata carries method=cooperative; paper_v3_config.json records the variant name and the override.

(The selected configuration is the frozen method `proposed_zero_sum`, (a, b) = (1.0, -1.0); the cooperative baseline is `cooperative`, (a, b) = (0.0, 0.0).)

The selected pair satisfies (1, -1) = 1/2 [(2, 0) + (0, -2)], so E8_one_sided and E8_swing_only are its two halves at the same role gap a - b = 2. Written as a common part (a+b)/2 and an antisymmetric part (a-b)/2, the five pairs are: selected (0, 1), same_sign (1, 0), reversed (0, -1), one_sided (1, 1), swing_only (-1, 1).

All four variants use exactly the auxiliary signal of the selected configuration, i.e. the rewards_mappo overlay {sigma_rp 0.4, w_pose_angvel 0.25, kappa 0.5}; q_scale, q_clip, warm-up, score normalization and every other setting are those of the frozen configuration (analytic_kl_v1, 3000 iterations, 4096 environments, identical networks, PPO settings, domain randomization; frozen training code hash 2faa248cac85c99cd1ad904def46088c5ac62194fe59548a413534e2b81cfcf2). The trainer is launcher_e8.py, which is launcher.py (SHA-256 5af6278fc1b37a83d85fef95c70d7309252b5a2fab766e76eaf16170c2892ad6) plus the four variants and the coefficient override described above.

Seeds 201-220 for each variant (n = 20 each, 80 training runs, each from scratch), queued in seed-major order. Final checkpoint model_3000.pt only. The comparison group is the selected configuration (stage-2 runs V3_wide_angvel_kappa, seeds 201-220, n = 20), evaluated earlier with the identical evaluator. Evaluation: stage-2 evaluator (evaluation seed 1, 512 environments, 1500 steps, command protocol v3) on low_friction (ground and all robot shapes 0.30), nominal, and push_x1.5. The E8 evaluator (evaluate_e8.py) is _method_v2/evaluate.py with two in-memory changes only: the argument check for --method additionally accepts the three frozen method names, and the storage root is the E8 storage directory. E8_swing_only checkpoints are evaluated with --method cooperative, which matches their run metadata; the evaluator does not use the allocation coefficients to compute any outcome.

## Hypotheses and analysis

Endpoint: falls per 100 episodes (100 * fall_event_count / episode_count) on low_friction. Training seed is the unit. Difference = selected configuration minus variant. Two-sided Monte Carlo permutation test of the mean difference (confirm_lowfric_v1 implementation, B = 1,000,000, numpy default_rng(20261122) reset per test, p = (b+1)/(B+1)), Welch 95% CI, Hedges g.

- H6: the selected (zero-sum) configuration has fewer low-friction falls than E8_same_sign.
- H7: the selected (zero-sum) configuration has fewer low-friction falls than E8_reversed.
- H8: the selected (zero-sum) configuration has fewer low-friction falls than E8_one_sided.
- H9: the selected (zero-sum) configuration has fewer low-friction falls than E8_swing_only.

H6-H9 form one Holm family of size four. A hypothesis is supported only if its Holm-adjusted p < 0.05 AND the mean difference is negative. If a variant has significantly FEWER falls than the selected configuration (Holm-adjusted p < 0.05 and positive difference) this is reported as such.

Wording rule for non-supported hypotheses. A variant is called "comparable to the selected configuration" only if the Welch 95% CI of the difference lies entirely within [-9.38, +9.38] falls per 100 episodes (half of the H1 difference of 18.76). A variant whose hypothesis is not supported and whose interval is not within this range is called "not distinguished from the selected configuration", and no comparability claim is made for it.

Secondary, descriptive with raw p (no claims): the same four comparisons on push_x1.5; nominal falls and velocity-tracking error; each variant versus the stage-2 cooperative baseline (C0_cooperative, seeds 201-220) on low_friction and push_x1.5; E8_one_sided versus E8_swing_only on low_friction.

Interpretation fixed in advance. If H6, H7, H8 and H9 are all supported, the paper may state that, among the five tested coefficient pairs with the selected auxiliary signal, only the antisymmetric pair gives the low-friction reduction. If at least one of them is not supported, the paper must state that the low-friction reduction is not specific to the antisymmetric (zero-sum) form, must name every variant whose hypothesis is not supported together with its difference and interval, and must not describe the zero-sum form as necessary. In every case all four outcomes are reported.

## Rules

No interim testing, optional stopping, tuning or checkpoint selection: H6-H9 are computed only after all 80 runs and their 240 evaluations are complete. Until then only job status, logs and the frozen allocation checks (ALLOCATION_STARTUP, ALLOCATION_WARMUP) are monitored; no evaluation outcome is read. No outcome-based exclusion. A crashed run is retried from scratch with the same seed (at most 3 attempts); a variant with a persistently missing run is reported as incomplete and its hypothesis is reported as not testable. All outcomes are reported regardless of direction or significance.

Resources: GPUs 0, 1, 3, 4, 5 only, at most five of our jobs, one per card; never GPUs 2, 6, 7 or other users' processes. Storage: /data2/xiuze_xia/jingwen/paper_v3_runs_e8/E8_* (the /data file system has too little free space for 80 runs; nothing on /data is deleted or moved). New launches stop while either /data or /data2 has less than 10 GiB free. No existing result is modified.
