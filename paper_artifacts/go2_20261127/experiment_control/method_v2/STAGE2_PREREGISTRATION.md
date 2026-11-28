# Stage 2 preregistration: independent method validation

Registered at 2026-11-23T15:01:58+08:00, before any stage 2 training or evaluation.
Selected variant: V3_wide_angvel_kappa. Frozen training code hash: 2faa248cac85c99cd1ad904def46088c5ac62194fe59548a413534e2b81cfcf2.
Stage 1 plan v2 SHA-256: 45bf243bf776e1ffceb55977c371013be9dcab4a1b2aa504ba98e19ce296bfa3.
Stage 1 selection SHA-256: fc62c63f38d6f53fcc87d56e2992e584fd48ec5231070c139c740b35a95c8ae2.
Stage 1 report SHA-256: 6d0e35d5ad1d34aa2bccba1814a5d50f6664dd3c635a6106fab218db73a3692a.

## Design

The selected variant keeps exactly the stage 1 rewards_mappo overlay: {"kappa": 0.5, "sigma_rp": 0.4, "w_pose_angvel": 0.25}.
All other frozen settings remain unchanged: analytic_kl_v1, 3000 iterations,
4096 environments, save_interval=500, identical networks, PPO, rewards,
normalizers, schedules and domain randomization. Each run starts from scratch.
Selected variant and C0_cooperative: seeds 201-220, n=20 each.
P0_default: seeds 201-212, n=12. Queue is seed-major, selected then C0 then P0
when applicable. If selected=P0, reuse its identical runs (40 unique runs),
H3 is not applicable and is assigned p=1 only for Holm family size accounting.
Otherwise there are 52 unique runs. No results are excluded based on outcome.

## Hypotheses and endpoints

H1 primary: selected variant has fewer low_friction falls/100 episodes than C0.
H2 secondary: selected variant has fewer push_x1.5 falls/100 episodes than C0.
H3 secondary: selected variant has fewer low_friction falls/100 episodes than P0.
Endpoint = 100 * fall_event_count / episode_count; time-limit endings are not falls.
Training seed is the unit of analysis. H1/H2 use 20 vs 20 seeds. H3 uses all
20 selected seeds versus the 12 P0 seeds, following the unpaired unequal-n
interpretation used in confirm_lowfric_v1; no paired test or common-seed subset.

## Evaluation and blinding

Do not evaluate or inspect any stage 2 evaluation outcome until ALL stage 2
training runs have completed. Then evaluate final model_3000.pt with its own
frozen normalizers, frozen confirm_lowfric_v1 evaluator and the stage 1 push
adapter. Conditions: low_friction, nominal, push_x1.5. Evaluation seed 1,
512 environments, 1500 steps, command protocol v3. Low friction is 0.30 on
ground/all robot shapes verified at runtime. Strong pushes use the frozen
supplement inject_push function (vx +/-1.8, vy +/-0.9 m/s every 2 seconds).
Nominal tracking and other metrics are descriptive only. No interim testing,
optional stopping, tuning or checkpoint selection.

## Statistical analysis

Reuse the confirm_lowfric_v1 analysis implementation. Difference = selected minus
comparator. Two-sided Monte Carlo test of absolute mean difference, 1,000,000
uniform random label permutations; independently reset NumPy default_rng to
20261122 for each hypothesis. p=(b+1)/(B+1), alpha=0.05. Use the same floating
point tie tolerance as the original implementation. H1 is supported only when
raw p<0.05 AND mean difference<0. H2/H3 form one Holm family of size 2; support
requires Holm-adjusted p<0.05 AND mean difference<0. Also report raw p-values,
permutation tail counts, Welch 95% CI (Satterthwaite df), Hedges g (pooled SD,
exact Gamma small-sample correction), and every seed's raw values. No stage 1
seed enters these tests. Report all outcomes in STAGE2_REPORT.md regardless of
significance or direction. Missing data prevent a complete confirmatory result.

## Resources and failures

Only GPUs 0, 1 and 4 are presently authorized; one of our tasks per GPU. Never
use 2,3,5,6,7 or touch other processes.
All outputs/caches/failed attempts stay under /data/xiuze_xia/jingwen/method_v2_runs.
Pause our processes and launches below 10 GiB free on /data and report.
For infrastructure failure only, archive the complete attempt and restart from
scratch exactly once with identical seed/config. Record every failure/restart
in DEVIATIONS.md. A second failure or non-infrastructure failure pauses review.
This registration is read-only with SHA-256; later deviations are appended to
DEVIATIONS.md, never edited here.
