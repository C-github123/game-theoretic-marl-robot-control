# Go2 MAPPO full-scale joint-limit diagnostic

## Result

The scale-1.0 violation is reproduced on official Unitree MuJoCo with DDS fixed
to domain 1 and interface `lo`. The rejected candidate target was never
published. The first violation in the tagged strict scan was:

- timestamp: `2026-09-01T20:03:43.747077200+08:00`
  (`1788264223.7470772` epoch seconds), controller elapsed `0.260079084 s`;
- joint: `RL_calf_joint`, training index `8`, SDK motor index `11`;
- base phase `0.519999981`, RL leg phase `0.019999981`, role `stance`, weight `1.0`;
- command `[0.300000012, 0, 0]`;
- q_current `-1.898432970`, q_default `-1.5`;
- raw swing `-2.014788389`, raw stance `2.805129051`, routed `2.805129051`;
- policy scale `1.0`, action scale `0.25`;
- q_target `-0.798717737`;
- hard range `[-2.722700119, -0.837759972]`;
- upper-limit exceed `0.039042234 rad`.

Only `0.260069 s` (14 policy samples) exists before this first violation because
it occurs before one full second of policy operation. It is not a single-step
actor spike. While RL was routed to swing, its inactive stance-calf output grew
from approximately `-0.32` to `4.76`. Across the phase-wrap smoothing transition,
the routed action changed `-1.702955 -> 1.607975 -> 2.805129`, and q_target changed
`-1.925739 -> -1.098006 -> -0.798718`; the second large routed step crossed the
upper limit. The complete available window is in
`mujoco_logs/first_violation_history_strict_scan_20260901.csv`.

## Joint limits

Isaac values below are the actual properties read back from the actor created by
Isaac Gym, not only a static URDF parse. Deploy values came from
`deploy_config.yaml`; MuJoCo values came from the loaded official `scene.xml`.
The displayed differences round to zero; the maximum float-representation
difference is `1.19019e-7 rad`.

| joint | Isaac lower | Isaac upper | deploy lower | deploy upper | MuJoCo lower | MuJoCo upper | max abs diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FL_hip_joint | -1.0472 | 1.0472 | -1.0472 | 1.0472 | -1.0472 | 1.0472 | 3.55e-8 |
| FL_thigh_joint | -1.5708 | 3.4907 | -1.5708 | 3.4907 | -1.5708 | 3.4907 | 5.32e-8 |
| FL_calf_joint | -2.7227 | -0.83776 | -2.7227 | -0.83776 | -2.7227 | -0.83776 | 1.19e-7 |
| FR_hip_joint | -1.0472 | 1.0472 | -1.0472 | 1.0472 | -1.0472 | 1.0472 | 3.55e-8 |
| FR_thigh_joint | -1.5708 | 3.4907 | -1.5708 | 3.4907 | -1.5708 | 3.4907 | 5.32e-8 |
| FR_calf_joint | -2.7227 | -0.83776 | -2.7227 | -0.83776 | -2.7227 | -0.83776 | 1.19e-7 |
| RL_hip_joint | -1.0472 | 1.0472 | -1.0472 | 1.0472 | -1.0472 | 1.0472 | 3.55e-8 |
| RL_thigh_joint | -0.5236 | 4.5379 | -0.5236 | 4.5379 | -0.5236 | 4.5379 | 2.90e-8 |
| RL_calf_joint | -2.7227 | -0.83776 | -2.7227 | -0.83776 | -2.7227 | -0.83776 | 1.19e-7 |
| RR_hip_joint | -1.0472 | 1.0472 | -1.0472 | 1.0472 | -1.0472 | 1.0472 | 3.55e-8 |
| RR_thigh_joint | -0.5236 | 4.5379 | -0.5236 | 4.5379 | -0.5236 | 4.5379 | 2.90e-8 |
| RR_calf_joint | -2.7227 | -0.83776 | -2.7227 | -0.83776 | -2.7227 | -0.83776 | 1.19e-7 |

The machine-readable table, including every signed difference and torque limit,
is `isaac_audit/joint_limit_comparison.csv`.

## Training action path

The current source establishes this path:

1. Each actor is an unconstrained final linear layer. Deterministic inference
   returns the Gaussian mean; there is no actor-side tanh or clamp
   (`multi_agent_actor_critic.py:72-77,110-125`).
2. The environment clips each swing and stance output to `[-100,100]`, blends by
   gait role, then clips the routed tensor to `[-100,100]`
   (`go2_env_mappo.py:332-351`).
3. The result is assigned to `self.actions` (`go2_env_mappo.py:353-356`).
4. For P control, the implicit q_target is
   `default_dof_pos + 0.25*self.actions`. There is no q_target clip
   (`legged_robot.py:323-327`).
5. PD torque is explicitly clipped to the URDF effort limits
   (`legged_robot.py:333`).
6. Actual q is not manually clamped in Python. Isaac/PhysX constrains the joint
   using the loaded URDF properties; the code stores those properties for
   reward/torque logic (`legged_robot.py:239-265`).

Therefore: actor output clip **NO**; routed action clip **YES, +/-100**; q_target
clip **NO**; torque clip **YES**; actual q is constrained by simulator joints.

## Original Isaac Gym episode and equivalence

The formal seed-3 checkpoint, SHA256
`0c22159ffabca993d689514402b066439d41cab55aea036a5bf184456464766e`,
ran for 1000 policy steps (20 s) at command `[0.3,0,0]` with no fall.

- q_target was outside the physical range on 44 steps: FL calf 41, RL calf 3.
  Maximum target exceed was `0.228741 rad` (FL calf) and `0.150063 rad`
  (RL calf).
- Strict actual-q comparison found four joint-sample exceedances across two
  steps. They are PhysX constraint-tolerance scale: maximum `0.000160158 rad`.
- Mean body-frame forward velocity was `0.379373 m/s`.
- Both role observations were saved as finite float32 arrays of shape
  `[1000,54]` in `isaac_audit/isaac_observations_1000.npz`.
- On exactly those observations: swing actor max error `0`, stance actor max
  error `0`, routed action max error `0`, q_target max error `0`.

Gait parameters are identical: period `0.5 s`, FL/FR/RL/RR offsets
`[0,0.5,0.5,0]`, stance threshold `0.55`, smoothing window `0.04`, and the same
wrap ramp. Across 1000 steps the maximum float clock difference was
`2.74181e-6`; role-mask and stance-weight errors were both zero. Phase/routing
equivalence therefore passes.

## PD comparison

Isaac computes
`clip(20*(q_target-q) - 0.5*dq, +/- effort_limit)`. LowCmd sends q_target,
`dq=0`, `kp=20`, `kd=0.5`, `tau=0`; the official bridge computes the same
unclipped expression. However, saturation differs:

- Isaac/deploy: hip and thigh `+/-23.7 Nm`, calf `+/-35.55 Nm`;
- official MuJoCo MJCF: hip and thigh `+/-23.7 Nm`, calf `+/-45.43 Nm`.

Thus the unclipped PD command law is equivalent, but end-to-end PD/torque
saturation is **FAIL**, not mathematically equivalent.

## Strict-safe MuJoCo scan

Every requested scale was run for at most 10 s with fail-closed safety. The
table uses conservative status when a confirmation contradicted the first run.

| scale | result | first failure/joint | target exceed | fall | min height | max roll | max pitch |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: |
| 0.55 | PASS twice | none | - | no | 0.28444 / 0.28756 | 0.05444 | 0.09418 |
| 0.60 | FAIL then PASS | fall/state timeout | - | yes first run | 0.11709 | 0.32566 | 0.14644 |
| 0.65 | PASS then FAIL | RL_calf target | 0.01682 | no | 0.25804 confirm | 0.18308 | 0.10489 |
| 0.70 | FAIL | RL_calf actual q | - | no | 0.14058 | 0.20985 | 0.39919 |
| 0.75 | FAIL | RL_calf actual q | - | no | 0.14032 | 0.11657 | 0.31248 |
| 0.80 | FAIL | RL_calf target | 0.03969 | no | 0.14267 | 0.19430 | 0.26418 |
| 0.85 | FAIL | RL_calf target | 0.04980 | no | 0.14015 | 0.19748 | 0.40547 |
| 0.90 | FAIL | RR_calf target | 0.20542 | no | 0.13916 | 0.30992 | 0.27538 |
| 0.95 | FAIL | RL_calf target | 0.01474 | no | 0.13440 | 0.19622 | 0.17113 |
| 1.00 | FAIL | RL_calf target | 0.03904 | yes | 0.11580 | 0.19267 | 0.10122 |

The maximum conservatively certified strict-safe scale is **0.55**. A single
run would have called 0.65 the maximum, but its confirmation failed at
`9.960 s`; 0.60 was also non-repeatable. Neither is certified strict-safe.

## Conditional training-equivalent mode

The requested prerequisites are not all true because end-to-end PD equivalence
fails on calf torque saturation. Consequently no
`--allow-training-equivalent-targets` mode was added and no full-scale 20 s run
was performed. This follows the requested safety gate rather than treating a
target clamp or reduced policy scale as a fix.

## Final status

STATUS: **PARTIAL**. The cause and all strict diagnostics are resolved, but a
training-equivalent full-scale test is intentionally blocked by the measured PD
torque-limit mismatch.

ROOT CAUSE: At the RL gait wrap, an inactive stance-calf output is re-routed at
full scale; training does not clip q_target and relies on torque/joint
constraints, while deployment rejects that candidate target against the same
physical calf limit.

