# Sensitivity training and q-logging audit

This audit concerns the frozen source snapshot under `source_snapshot/ours`.
It does not alter any completed training output.

## q data flow

In `legged_gym/envs/go2/go2_env_mappo.py`:

- `_zero_sum_schedule_scale()` (lines 581--601) returns the configured
  `adv_q_scale` (`q_scale`) multiplied by the existing warmup/ramp multiplier.
- `compute_reward()` (lines 687--691) computes
  `q_t_raw = s_prog_bar - kappa*s_pose_bar` and
  `raw_q = schedule_scale*q_t_raw`.
- Lines 695--700 set `q_t = raw_q`, define
  `clip_mask = (abs(q_t) >= q_clip - 1e-6)`, and then replace it with
  `q_t = clamp(q_t, -q_clip, +q_clip)`.
- Lines 711--720 pass this post-clipping `q_t` into
  `apply_reward_allocation`; therefore the reward uses post-clipping q.

The mathematical relation is therefore:

```text
q_preclip = ramp(iteration) * q_scale * (s_prog_bar - kappa*s_pose_bar)
clip_mask = 1[abs(q_preclip) >= q_clip - 1e-6]
q_postclip = clamp(q_preclip, -q_clip, +q_clip)
```

## Why q_abs can exceed q_clip

`reset_idx()` (lines 782--785) accumulates `abs(q_t)` and `clip_mask` over
control steps, then divides both by `max_episode_length_s` (20 seconds). Thus
the exported `rew_q_abs` is a duration-normalized accumulated absolute signal,
not a per-step post-clip absolute value. Likewise `rew_q_clip_frac` is a
clip-hit rate per second, not a fraction in [0,1]. The runner maps these fields
without changing their units (`rsl_rl_marl/runners/mappo_on_policy_runner.py`
lines 705--708 and 861--875).

Consequently, the old interpretation of `rew_q_clip_frac=0.0398` as 3.98%
was incorrect. For the 20-second, 1000-control-step episodes it corresponds
approximately to 0.0398/50 = 0.000796, or 0.08% of control steps, subject to
episode censoring and the exact logged denominator.

## Validity conclusion

The source code confirms that clipping is active in reward calculation. The
existing training logs are sufficient to compare the exported clip-hit rate,
but not to report it as a dimensionless fraction without conversion. A later
runtime/evaluation capture should report `q_preclip`, `q_postclip`, and the
per-step mask directly and verify `abs(q_postclip) <= q_clip`.

The incomplete `qclip_0p015_s1_3000` run remains an infrastructure recovery,
not a scientific invalidation. No formal evaluation or final sensitivity
claim should include it until its iteration-3000 checkpoint exists.
