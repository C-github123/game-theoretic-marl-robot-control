# Stage 1 evaluation amendment v2: push_x1.5

Amendment written at **2026-11-23T03:27:42+08:00**, before any Stage 1
checkpoint was evaluated. The original `STAGE1_PLAN.md` is preserved,
immutable, and its SHA-256 is unchanged. This v2 file supersedes only the
Stage 1 push condition, the Stage 1 score condition, and the corresponding
Stage 2 H2 push condition. Training variants, seeds, training configuration,
selection gate structure, statistical method, and all other evaluation
conditions remain unchanged.

## Reason for amendment

An independent supplementary evaluation, using training seeds 1-8 and methods
outside this experiment, was available before this amendment and before any
method_v2 evaluation result. It showed that `push_x2.0` and `push_x2.5` were
saturated: all eight methods had 91-96 falls per 100 episodes, so those levels
cannot distinguish methods. The independent `push_x1.5` results had separation:
Proposed 61, Cooperative 42, PPO 86, and Same sign 84 falls per 100 episodes.
These observations are not produced by, and do not include, any method_v2
training or evaluation result.

## Unchanged training registration

Use the frozen snapshot
`runs/unified_retrain/_control/20261113_coefficient_fix/snapshot` with frozen
code hash
`2faa248cac85c99cd1ad904def46088c5ac62194fe59548a413534e2b81cfcf2`.
No frozen source is edited. The six variants, reward-only in-memory overlays,
seeds 101-104, 3000 iterations, 4096 environments, analytic_kl_v1,
save_interval=500, networks, PPO settings, schedules, domain randomization,
and q_t diagnostics are exactly those in `STAGE1_PLAN.md`.

## Amended evaluation

After all 24 runs complete, evaluate `model_3000.pt` with its own frozen
normalizers using the same frozen evaluator, evaluator seed 1, 512 environments,
1500 steps, and command protocol v3. Conditions are `low_friction`, `nominal`,
and **`push_x1.5`**. Random friction, random pushes, and observation noise
remain disabled as specified in the original plan.

The push adapter is the same `inject_push` implementation from
`runs/unified_retrain/_analysis/supplement/evaluate.py`, including alternating
directions, 2-second interval, root-velocity overwrite, and writeback checks.
Only the selected protocol level changes to `push_x1.5`: `vx = +/-1.8 m/s` and
`vy = +/-0.9 m/s`. The source protocol and supplement files remain read-only;
the evaluator resolves and records this existing level and its source hashes.

Falls per 100 episodes remain `100 * fall_event_count / episode_count`, with
time-limit terminations excluded. Nominal tracking remains
`velocity_tracking_error`.

## Amended screening rule

The nominal tracking admissibility gate remains the same: each P0-V4 variant
must have a four-seed mean no greater than 1.15 times the C0 mean. The per-seed
score is now:

`low_friction falls/100 episodes + push_x1.5 falls/100 episodes`.

Select the eligible variant with the smallest four-seed mean score only if it
is strictly lower than C0. Ties use the fixed order P0, V1, V2, V3, V4. If no
variant improves C0, report that Stage 1 found no better variant and stop. All
24 runs and all three amended conditions are required; no missing outcome is
treated as zero. This remains exploratory screening with n=4 and makes no
significance claim.

## Stage 2 amendment

If Stage 1 selects a variant, create the read-only Stage 2 preregistration
before Stage 2 training. H1 remains selected minus C0 on `low_friction`. H2 is
now selected minus C0 on **`push_x1.5`**. H3 remains selected minus P0 on
`low_friction`. Stage 2 uses fresh seeds and the previously registered sample
sizes, permutation test, RNG seed, Holm correction, confidence intervals,
Hedges g, and reporting rules. The Stage 2 push adapter uses `vx +/-1.8` and
`vy +/-0.9` m/s with all other implementation details unchanged.

## Resources and audit

The user authorized physical GPUs **0, 1, and 4**, one method_v2 task per GPU;
GPUs 2, 3, 5, 6, and 7 remain forbidden. The supplementary evaluation has
completed and no method_v2 evaluation process or output exists at amendment
time. Existing training processes are not interrupted by this amendment.
Training outputs remain under `/data/xiuze_xia/jingwen/method_v2_runs/` and the
10 GiB `/data` free-space pause remains in force. Any infrastructure failure
is archived and restarted once as previously registered.

This amendment is hashed separately from the original plan. Later deviations
are appended to `DEVIATIONS.md`; this file is not edited after hashing.
