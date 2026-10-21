# Go2 MAPPO deployment joint-target safety report

## Status

STATUS: **PARTIAL**

The deployment-only command layer, property tests, six requested
`policy_scale=1.0` experiments, and failure analysis are complete. No limiter
completed 20 s with zero actual-joint violations, so none qualified for the
conditional 60 s stage.

This work did not modify the actor, checkpoint, reward, observation, gait
routing, phase, action scale, Kp/Kd, or torque limits. It did not use a real
robot. DDS remained hard-fixed to domain 1 on `lo`; real LowCmd remains
disabled.

## Training and deployment target semantics

The two quantities are intentionally distinct:

```text
TRAINING_RAW_Q_TARGET = default_q + 1.0 * action_scale * routed_action
DEPLOYMENT_SAFE_Q_TARGET = limiter(TRAINING_RAW_Q_TARGET)
published LowCmd.q = DEPLOYMENT_SAFE_Q_TARGET
```

The policy still computes the original raw action, routed action, and raw
target without mutation. CSV logs contain `raw_q_target_*`, `safe_q_target_*`,
`delta_q_*`, and `clip_amount_*` for every joint. The compatibility
`q_target_*` column is explicitly the command actually published, namely the
safe target.

The deployment safety layer modifies the commanded target for real-robot
safety design. It is **not** numerically equivalent to the original Isaac Gym
action path and no training-equivalence claim is made.

## Limiter definitions

For joint lower limit `l`, upper limit `u`, experimental margin `m`, and smooth
shoulder width `w=0.2 rad`, define:

```text
a = l + m
b = u - m
```

The tested margins are exactly `0`, `0.02`, and `0.05 rad`.

### hard_limit

```text
safe(x) = clip(x, a, b)
```

### smooth_limit

```text
                    a + w exp((x-(a+w))/w),  x < a+w
safe(x) =           x,                       a+w <= x <= b-w
                    b - w exp(-(x-(b-w))/w), x > b-w
```

At both identity joins, function value and first derivative match exactly:
`safe(x)=x` and `d safe/dx=1`. Each shoulder has a strictly positive
derivative and approaches its safe boundary asymptotically, so the map is C1
continuous, monotonic, and cannot cross `[a,b]`. It is not a disguised hard
clip.

The property sweep tested input from each physical limit minus 0.2 rad through
that limit plus 0.2 rad for all 12 joints, both boundaries, both modes, and all
three margins: 144/144 cases PASS. It found no NaN/Inf or bound exceedance;
the maximum float32 value error at an analytic smooth join was
`1.80817e-7 rad`. Evidence:
`deploy_go2/deployment_joint_safety/limiter_property_summary.json`.

## Simulator-only protection

The limiter is accepted only with exact `--policy-scale 1.0`, a listed margin,
and the exact MuJoCo DDS transport. Before the LowCmd loop starts it verifies
domain 1, interface `lo`, a live `--training-equivalent` headless process,
scene and torque-test hashes, exact actuator limits, and a PASS torque
equivalence report. It is mutually exclusive with
`--allow-training-equivalent-targets`. Missing attestation and dry-run/hold
misuse were directly tested and rejected.

`SafetySupervisor` validates the safe target normally; the limiter does not
use the old target-limit bypass. Actual q, torque, NaN/Inf, state freshness,
DDS timeouts, synchronization, orientation, base height, and inference timing
remain fail-closed. The headless process additionally audits actual q at 200
Hz only while the latest LowCmd has nonzero Kp, excluding post-test passive
shutdown from acceptance decisions.

Offline runtime/safety regression: **83/83 PASS**.

## Full-scale matrix

All runs used `policy_scale=1.0`, target `vx=0.3 m/s`, the independent
calf-35.55-Nm training-equivalent MJCF, policy 50 Hz, LowCmd 500 Hz, and physics
200 Hz. Metrics below end at the first hard trigger; none are presented as a
completed 20 s average.

| mode | margin rad | 20 s | 60 s | stop time s | mean vx m/s | vx error m/s | forward distance m | falls before stop | actual q violations (200 Hz) | clip % of policy steps | max clip rad | min height m | max roll rad | max pitch rad |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hard_limit | 0.00 | FAIL | NOT RUN | 4.3462 | 0.172750 | -0.127250 | 0.760360 | 0 | 39 | 14.220% | 0.274404 | 0.184296 | 0.176507 | 0.198503 |
| hard_limit | 0.02 | FAIL | NOT RUN | 4.4201 | 0.175353 | -0.124647 | 0.739637 | 0 | 65 | 16.667% | 0.639669 | 0.203754 | 0.240181 | 0.171924 |
| hard_limit | 0.05 | FAIL | NOT RUN | 4.7401 | 0.152650 | -0.147350 | 0.644375 | 0 | 91 | 29.412% | 1.044609 | 0.175958 | 0.960169 | 0.219806 |
| smooth_limit | 0.00 | FAIL | NOT RUN | 3.0831 | 0.269497 | -0.030503 | 0.836099 | 0 | 6 | 35.714% | 0.219461 | 0.209183 | 0.358301 | 0.105265 |
| smooth_limit | 0.02 | FAIL | NOT RUN | 1.7001 | 0.271788 | -0.028212 | 0.481097 | 0 | 5 | 52.326% | 0.166242 | 0.220988 | 0.122751 | 0.114692 |
| smooth_limit | 0.05 | FAIL | NOT RUN | 3.2401 | 0.235391 | -0.064609 | 0.802381 | 0 | 37 | 52.469% | 0.423433 | 0.195743 | 0.240515 | 0.168502 |

The hard-0.05 recovery log later crossed fall height after its actual-joint
trigger; the controlled pre-trigger window shown above had zero falls. This
does not change its FAIL result. No run was eligible for 60 s because all had
authoritative actual-q violations and a critical safety trigger.

First hard triggers:

| mode | margin rad | trigger joint | trigger time s | reason |
| --- | ---: | --- | ---: | --- |
| hard_limit | 0.00 | RL_calf | 4.3462 | actual q exceeded physical limit plus 0.05-rad runtime safety margin |
| hard_limit | 0.02 | RL_calf | 4.4201 | same |
| hard_limit | 0.05 | RR_calf | 4.7401 | same |
| smooth_limit | 0.00 | RL_calf | 3.0831 | same |
| smooth_limit | 0.02 | RR_calf | 1.7001 | same |
| smooth_limit | 0.05 | RR_calf | 3.2401 | same |

The smallest authoritative violation count was smooth_limit/0.02 (5 physics
samples), but it failed earliest and is not a safe candidate. Smooth_limit/0.05
reduced maximum physical-limit exceedance to about 0.050396 rad, yet still had
37 violating physics samples and crossed the runtime hard margin. There is no
best qualifying configuration.

## Raw violations and correction magnitude

`clip events` below means policy steps with at least one nonzero correction.
The mean and p95 are over all 12 joint-step `|delta_q|` samples, as requested.
Because fewer than 5% of joint-step samples were modified, p95 is exactly zero
in every run; active-only statistics are included to expose correction size.

| mode | margin | policy steps | raw target violations | clip events | clip % | joint clips | mean abs delta rad | p95 abs delta rad | max abs delta rad | active mean rad | active p95 rad | all-joint torque range Nm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| hard_limit | 0.00 | 218 | 31 | 31 | 14.220% | 31 | 0.000936 | 0 | 0.274404 | 0.078975 | 0.202454 | [-20.5113, 28.0812] |
| hard_limit | 0.02 | 222 | 34 | 37 | 16.667% | 40 | 0.002310 | 0 | 0.639669 | 0.153828 | 0.521431 | [-20.5287, 26.2358] |
| hard_limit | 0.05 | 238 | 59 | 70 | 29.412% | 72 | 0.006045 | 0 | 1.044609 | 0.239766 | 0.631929 | [-23.6010, 31.3381] |
| smooth_limit | 0.00 | 154 | 25 | 55 | 35.714% | 55 | 0.002435 | 0 | 0.219461 | 0.081803 | 0.193132 | [-11.1664, 27.8255] |
| smooth_limit | 0.02 | 86 | 12 | 45 | 52.326% | 45 | 0.002577 | 0 | 0.166242 | 0.059095 | 0.150858 | [-12.4302, 23.9932] |
| smooth_limit | 0.05 | 162 | 21 | 85 | 52.469% | 92 | 0.003759 | 0 | 0.423433 | 0.079434 | 0.292359 | [-19.5415, 27.5653] |

No natural-policy run reached the aligned ±35.55-Nm calf torque ceiling, so
torque saturation was again not the failure mechanism.

## Per-joint clipping

Only calf joints were corrected. Every hip and thigh has clip count 0, maximum
correction 0, and mean correction 0 in all six experiments.

| mode | margin | joint | clip count | max correction rad | mean correction when active rad |
| --- | ---: | --- | ---: | ---: | ---: |
| hard_limit | 0.00 | FL_calf | 17 | 0.125371 | 0.065501 |
| hard_limit | 0.00 | FR_calf | 0 | 0 | 0 |
| hard_limit | 0.00 | RL_calf | 8 | 0.144159 | 0.062781 |
| hard_limit | 0.00 | RR_calf | 6 | 0.274404 | 0.138744 |
| hard_limit | 0.02 | FL_calf | 17 | 0.233557 | 0.085803 |
| hard_limit | 0.02 | FR_calf | 1 | 0.003288 | 0.003288 |
| hard_limit | 0.02 | RL_calf | 11 | 0.235316 | 0.127633 |
| hard_limit | 0.02 | RR_calf | 11 | 0.639669 | 0.298837 |
| hard_limit | 0.05 | FL_calf | 24 | 0.174173 | 0.074944 |
| hard_limit | 0.05 | FR_calf | 3 | 0.186933 | 0.108993 |
| hard_limit | 0.05 | RL_calf | 12 | 0.324306 | 0.174872 |
| hard_limit | 0.05 | RR_calf | 33 | 1.044609 | 0.395122 |
| smooth_limit | 0.00 | FL_calf | 43 | 0.219461 | 0.089002 |
| smooth_limit | 0.00 | FR_calf | 0 | 0 | 0 |
| smooth_limit | 0.00 | RL_calf | 10 | 0.096551 | 0.063727 |
| smooth_limit | 0.00 | RR_calf | 2 | 0.030175 | 0.017415 |
| smooth_limit | 0.02 | FL_calf | 30 | 0.166242 | 0.071862 |
| smooth_limit | 0.02 | FR_calf | 3 | 0.006522 | 0.004905 |
| smooth_limit | 0.02 | RL_calf | 4 | 0.072293 | 0.045984 |
| smooth_limit | 0.02 | RR_calf | 8 | 0.091409 | 0.038094 |
| smooth_limit | 0.05 | FL_calf | 50 | 0.423433 | 0.067013 |
| smooth_limit | 0.05 | FR_calf | 8 | 0.201785 | 0.094632 |
| smooth_limit | 0.05 | RL_calf | 10 | 0.122661 | 0.044875 |
| smooth_limit | 0.05 | RR_calf | 24 | 0.353976 | 0.114643 |

Across the six attempts, the 335 joint corrections were distributed as:

1. FL_calf: 181 (54.030%)
2. RR_calf: 84 (25.075%)
3. RL_calf: 55 (16.418%)
4. FR_calf: 15 (4.478%)

FL_calf and RL_calf were therefore explicitly covered, but RR_calf became the
second most affected joint and the trigger joint in three configurations.

## Gait-phase localization

The most affected base phases by normalized joint clips per available policy
step were:

| base phase | joint clips / policy step | activation-step percentage |
| ---: | ---: | ---: |
| 0.16 | 0.6000 | 55.556% |
| 0.12 | 0.5870 | 56.522% |
| 0.08 | 0.5652 | 56.522% |
| 0.20 | 0.5556 | 51.111% |
| 0.00 | 0.4783 | 43.478% |
| 0.04 | 0.4783 | 47.826% |

For the prior inactive-stance-calf hypothesis, a leg-specific wrap re-entry was
defined as `leg_phase <= 0.12` with `stance_weight >= 0.999`. This covers base
phase 0–0.12 for FL/RR and the corresponding half-cycle wrap around 0.52–0.60
for FR/RL. It accounted for 131/335 corrections (39.104%). Thus inactive stance
calf output re-entering at gait wrap remains a major source, but it is not the
majority source: calf correction continues into steady stance. Only 1/335
corrections occurred while the routing stance weight was in a blend transition.

Structured phase and per-experiment evidence:
`deploy_go2/mujoco_logs/deployment_limiter_matrix/deployment_limiter_analysis_20260901.json`.

## Conclusion

Raw full-scale policy produces out-of-limit targets: **YES**.

Best mode: **NONE**  
Best margin: **NONE**

FULL-SCALE POLICY WITH DEPLOYMENT SAFETY: **FAIL**

All six deployment-only target limiters failed actual-joint safety before 20
seconds. Therefore safe-target shaping alone is insufficient for this policy in
the tested cross-simulator dynamics. No policy scale reduction was attempted.

Requires retraining for safe deployment: **YES**. A policy intended to operate
behind bounded hardware commands should be trained or fine-tuned with bounded
q targets or bounded actions so it observes and compensates for the safety
layer during training. No retraining was started in this task.

Recommended future real-robot command safety strategy: keep an independently
enforced hard physical joint envelope as the final authority, with a continuous
pre-limit command shaper, rate/velocity/torque bounds, state-machine enable
conditions, watchdog, stale-state stop, and verified damping/estop behavior.
The current smooth limiter may be a component, but **none of the tested
configurations is validated for hardware**; it must be paired with a bounded
policy and bench/simulator validation before real LowCmd can be considered.

Remaining REAL blockers:

1. REAL_BASE_LINEAR_VELOCITY_SOURCE_REQUIRED
2. REAL_IMU TODO_VERIFY_ON_ROBOT
3. REAL joint sign/zero TODO_VERIFY_ON_ROBOT
4. REAL LowCmd state machine/watchdog TODO

## Evidence and integrity

- Matrix JSON:
  `deploy_go2/mujoco_logs/deployment_limiter_matrix/deployment_limiter_matrix_20260901.json`
- Matrix CSV:
  `deploy_go2/mujoco_logs/deployment_limiter_matrix/deployment_limiter_matrix_20260901.csv`
- Analysis JSON:
  `deploy_go2/mujoco_logs/deployment_limiter_matrix/deployment_limiter_analysis_20260901.json`
- Limiter implementation: `deploy_go2/deployment_joint_safety.py`
- Property test: `deploy_go2/verify_deployment_joint_safety.py`
- Matrix runner: `deploy_go2/run_deployment_limiter_matrix.py`
- Checkpoint and both TorchScript actors are unchanged.
- `deploy/deploy_mujoco/deploy_mujoco.py` was not modified in this phase.
- Official `unitree_mujoco` source was not modified.
