# Reproducibility notes

## Provenance level

`new/mappo_zero` is the strongest paper-code candidate because it contains the final launch
parameters, six canonical 3000-iteration runs, the final evaluator, the 18-row robustness source,
and final plotting inputs. It is still marked **LIKELY**, not **CONFIRMED**, as the exact source
commit was not stored and several current source files postdate the final evaluation.

## Canonical training seeds

| Seed | Cooperative run | Game-theoretic run |
|---:|---|---|
| 1 | `rough_go2_mappo_main3seed/May22_14-24-57_baseline_s1_3000` | `rough_go2_mappo_main3seed/May22_16-04-19_zero_sum_q0015_s1_3000` |
| 2 | `rough_go2_mappo_main3seed_fixed/May23_18-28-50_baseline_s2_3000` | `rough_go2_mappo_main3seed_fixed/May23_19-52-14_zero_sum_q0015_s2_3000` |
| 3 | `rough_go2_mappo_main3seed_fixed/May23_21-04-32_baseline_s3_3000` | `rough_go2_mappo_main3seed_fixed/May23_22-05-04_zero_sum_q0015_s3_3000` |

The original runs named seed 2 and seed 3 actually logged `Setting seed: 1`; they are excluded.

## Known numerical inconsistencies

1. Retained nominal summaries report T90 `2116 ± 63.46` and `2279 ± 17.44`, while the paper
   reports `2172 ± 22` and `2191 ± 18`. Direct recomputation under several plausible windows does
   not reproduce the paper values.
2. The stored reward ratio `97.9% ± 0.3%` came from a summary bug: `zero_sum_q0015` matched the
   runner's broad `"q0"` baseline-name test, and seed 2 was divided by the seed-3 baseline.
   Correct seed-paired ratios are 97.80194%, 97.49572%, and 98.23866%, giving
   `97.84544% ± 0.37337` percentage points (sample standard deviation), or `97.8% ± 0.4%` at one
   decimal place.
3. Command-change baseline episode lengths are 668.3333, 501.5 and 668.6667. Their mean is 612.8
   and sample standard deviation is 96.4; no retained source produces the paper's `±45.1`.

Precomputed result artifacts are not included in the release repository. Generate fresh outputs
with the supplied evaluation and summary scripts when validating a checkout.

## Evaluation semantics

- All 18 evaluations use three different training seeds and a fixed environment seed of 1.
- The retained historical robustness launchers did not pass reward-allocation flags. With the
  retained source this selects `adv_q_scale=0.001`, `kappa=0.10`, `q_clip=0.03`, warmup 100 and
  ramp end 500 for both labels instead of disabling `q_t` for Cooperative and using the paper-final
  settings for Ours. The exact source snapshot used for those evaluations was not preserved.
  Therefore the retained `role_gap_std` values, including their reported improvement, are
  **UNCERTAIN** with respect to the paper-final allocation parameters.
- `scripts/eval_paper_3seed.sh` deliberately fixes that historical omission for new evaluations:
  it disables `q_t` for Cooperative and passes `0.0015/0.20/0.03/80/140` for Ours. Checkpoint
  policy actions and action-derived tracking, survival, pitch, slip, settling and recovery metrics
  do not depend on reward recomputation; reward-derived role-gap diagnostics do.
- `pitch_rms` is `sqrt(mean(projected_gravity_x ** 2))`, not a direct Euler-angle RMS.
- `role_gap_std` is a population standard deviation over 1500 per-step cross-environment means.
- `recovery_time` averages successful recoveries only; failures do not enter as timeout values.
- Reward EMA state is not stored in checkpoints and is rebuilt during evaluation. Policy actions
  are unaffected, but reward/role-gap diagnostics do not restore the training-end EMA state.

## Implementation boundaries

- Actor and critic inputs are both 54-dimensional. The critics use a common/global role-mask view
  but do not receive additional privileged state.
- Each role actor emits 12 action dimensions; the environment routes active leg dimensions. The
  historical PPO loss sums log probabilities and entropy over all 12 dimensions without an active
  action mask.
- A historical document claimed non-role joint-state masking, but the retained local observation
  implementation exposes the full joint state plus a role mask.
