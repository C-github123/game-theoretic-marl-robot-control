# Analytic-KL hyperparameter definitions

The frozen proposed zero-sum implementation defines the reward signal as

```text
q_raw       = s_prog_bar - kappa * s_pose_bar
q_unclipped = schedule(iteration) * q_scale * q_raw
q_t         = clamp(q_unclipped, -q_clip, +q_clip)
r_stance    = shared + stance_role + q_t
r_swing     = shared + swing_role - q_t
```

`schedule(iteration)` is the existing zero-sum warmup/ramp schedule. `q_scale`
is the resolved-config alias for the implementation field `adv_q_scale`; it
scales the signed q term after construction of `q_raw`. `kappa` weights the
posture score inside `q_raw`. `q_clip` clips the final signed q reward after
the schedule and scale, not the raw score and not the diagnostic q components.

The environment logs `rew_q_t`, `rew_q_abs`, and `rew_q_clip_frac`; these are
scalar per-step/episode summaries and do not retain the full environment-time
tensor history.
