# Unitree Go2 MAPPO training-equivalent torque / full-scale report

STATUS:
PARTIAL

Torque source:
Isaac:
`new/mappo_zero/legged_gym/envs/go2/go2_config.py:51` selects
`new/mappo_zero/resources/robots/go2/urdf/go2.urdf`. The four calf joints have
`<limit effort="35.55">` at URDF lines 283, 542, 801, and 1060.
`new/mappo_zero/legged_gym/envs/base/legged_robot.py:251-259` copies the asset
DOF `props["effort"]` into `self.torque_limits`, and lines 322-333 clip the PD
torque to those limits. The value is therefore sourced from the URDF asset
property, not a Go2 Python torque constant.

MuJoCo:
`/data/xiuze_xia/jingwen/unitree_mujoco/unitree_robots/go2/go2.xml:22-25`
defines knee-class `<motor ctrlrange="-45.43 45.43">`; the four calf motors
inherit that class at lines 225, 228, 231, and 234. The official SDK bridge at
`/data/xiuze_xia/jingwen/unitree_mujoco/simulate_python/unitree_sdk2py_bridge.py:111-123`
writes the unclipped PD expression to `mj_data.ctrl`; MuJoCo's actuator
`ctrlrange` supplies the saturation. No extra SDK clamp, `forcerange`, motor
model, or non-unit gear change is involved.

Torque equivalence:
Hip: PASS
Thigh: PASS
Calf: PASS
maximum error: 0 Nm

The signed forced-saturation test covered all 12 actuators (24 cases), using
the bridge-equivalent `kp=20`, `kd=0.5`, zero feed-forward torque, and a
position error that requested ±200 Nm. Applied `actuator_force`, joint
`qfrc_actuator`, and torque sensor values all matched: hip ±23.7 Nm, thigh
±23.7 Nm, and calf ±35.55 Nm. Detailed evidence:
`deploy_go2/torque_equivalence_report.md` and
`deploy_go2/torque_equivalence/torque_saturation_cases.csv`.

Training-equivalent MJCF:
`/data/xiuze_xia/jingwen/unitree_rl_gym/deploy_go2/mujoco_training_equivalent/scene_training_equivalent.xml`

The independent robot XML is
`deploy_go2/mujoco_training_equivalent/go2_training_equivalent.xml`. Its only
semantic robot-model difference is knee/calf `ctrlrange` ±45.43 → ±35.55;
the scene changes only its include filename, and copied assets are
byte-identical. Mass, inertia, joint ranges, friction, damping, gear, geometry,
contact, and motor order are unchanged. The official `unitree_mujoco` worktree
remained clean at commit `4134cb5dc7ff1ba7f484deda48b5274b58694519`.

Training-equivalent target mode:
IMPLEMENTED
simulator-only protection:
PASS

`--allow-training-equivalent-targets` is accepted only with
`--policy-scale 1.0`. Before any controller LowCmd loop starts, it verifies:
fixed DDS domain 1 and `lo`; exact `MujocoDDSClientTransport`; a live headless
process whose command line includes `--training-equivalent`; selected scene
and torque-report hashes; exact 12 actuator limits; and a PASS signed torque
test. A no-attestation invocation was directly tested and rejected. The mode
only turns commanded target-limit rejection into a recorded event. Actual q,
torque, NaN/Inf, stale state, DDS timeout, orientation, fall, inference time,
and state synchronization remain fail-closed. Real-robot code exposes no such
flag and no real LowCmd path was run.

Full-scale MAPPO:

20 s:
FAIL — hard-stopped at 0.690441 s, so this is not a completed 20 s result.
falls:
0 before the hard stop
target vx:
0.300000 m/s
mean vx:
0.230173 m/s over the 0–0.690441 s pre-trigger window
min height:
0.306854 m over the pre-trigger window
max roll:
0.047382 rad over the pre-trigger window
max pitch:
0.099042 rad over the pre-trigger window

The pre-trigger forward displacement was 0.150463 m (planar 0.151933 m).
At the exact trigger, height was 0.325410 m, body velocity was
`[0.444614, 0.092455, 0.255230] m/s`, and RPY was
`[-0.011649, 0.099042, 0.031198] rad`; this was an actual-joint hard stop, not
a fall or orientation stop.

60 s:
NOT RUN — the 20 s prerequisite failed.

q_target outside physical range:
count:
8 joint-samples before and including the trigger candidate, all FL calf. The
first occurred at 0.520081 s: target -0.711063 rad versus upper limit
-0.837760 rad. The target was recorded and allowed as designed.

actual q outside physical range:
count:
1 joint-sample in the policy pre-trigger window, FL calf at the hard stop.
max exceed:
0.153460 rad (`q=-0.684300`, upper limit `-0.837760`). The independent
headless 200 Hz `qpos` audit reproduced the same 0.153460 rad maximum, ruling
out a DDS-only sensor artifact. Recovery/damping samples after the stop are
not included in this policy-window count.

calf torque saturation:
expected ±35.55
observed:
exactly -35.55/+35.55 Nm in every signed forced-saturation calf test. During
the failed natural policy window, calf torque ranged from -11.559861 to
+18.844227 Nm and saturation count was 0.

## Per-joint pre-trigger metrics (0–0.690441 s)

| joint | actual q min | actual q max | q_target min | q_target max | torque min Nm | torque max Nm | target outside | actual outside | saturation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FL_hip_joint | -0.035092 | 0.299654 | -0.218715 | 0.172319 | -6.894006 | 2.631332 | 0 | 0 | 0 |
| FL_thigh_joint | -0.569688 | 1.046595 | 0.111529 | 0.923382 | -11.104036 | 17.747967 | 0 | 0 | 0 |
| FL_calf_joint | -2.082728 | -0.684300 | -2.253966 | -0.385316 | -7.020198 | 17.440176 | 8 | 1 | 0 |
| FR_hip_joint | -0.075836 | 0.017175 | -0.112514 | 0.286386 | -1.859681 | 5.842407 | 0 | 0 | 0 |
| FR_thigh_joint | 0.578947 | 1.005741 | 0.513849 | 1.082274 | -2.335393 | 5.566051 | 0 | 0 | 0 |
| FR_calf_joint | -2.109607 | -1.746818 | -2.167411 | -1.132269 | -3.369095 | 18.117769 | 0 | 0 | 0 |
| RL_hip_joint | -0.077922 | 0.053564 | -0.291078 | 0.154474 | -4.640779 | 2.957856 | 0 | 0 | 0 |
| RL_thigh_joint | 0.900000 | 1.425743 | 0.971180 | 1.517586 | -6.445604 | 9.815296 | 0 | 0 | 0 |
| RL_calf_joint | -1.881933 | -1.035578 | -2.040902 | -0.874621 | -11.559861 | 14.966383 | 0 | 0 | 0 |
| RR_hip_joint | -0.072270 | 0.073587 | -0.168775 | 0.225583 | -2.359163 | 4.524798 | 0 | 0 | 0 |
| RR_thigh_joint | 0.883575 | 1.458151 | 0.938805 | 1.617412 | -4.384780 | 9.085563 | 0 | 0 | 0 |
| RR_calf_joint | -2.005677 | -1.470597 | -2.024127 | -0.916790 | -3.350527 | 18.844227 | 0 | 0 | 0 |

## Isaac Gym versus Unitree MuJoCo

| metric | Isaac Gym 20 s | Unitree MuJoCo attempted 20 s |
| --- | ---: | ---: |
| target vx m/s | 0.300000 | 0.300000 |
| mean body vx m/s | 0.379373 | 0.230173 (only 0–0.690441 s) |
| mean vx - target m/s | +0.079373 | -0.069827 (only 0–0.690441 s) |
| falls | 0 | 0 before hard stop |
| min height m | not recorded in existing Isaac audit | 0.306854 |
| max abs roll rad | not recorded in existing Isaac audit | 0.047382 |
| max abs pitch rad | not recorded in existing Isaac audit | 0.099042 |
| q_target violations | 44 | 8 before hard stop |
| actual q violations | 4 (max 0.000160 rad) | 1 (max 0.153460 rad) |

Isaac vs MuJoCo locomotion:
FAIL — MuJoCo made forward progress and had not fallen, but it did not remain
within critical actual-joint safety limits long enough to complete 20 s. No
claim of trajectory identity is made.

## Current failure localization and first divergence

The complete requested one-second pre-divergence interval is necessarily
0–0.690441 s because the trigger occurred before one second; all 33 controller
samples are in
`deploy_go2/mujoco_logs/training_equivalent_failure_predivergence_1s.csv`.
The structured analysis is
`deploy_go2/mujoco_logs/training_equivalent_failure_analysis.json`.

The simulator states already differ at the first sample: FL calf actual q is
-1.800000 in MuJoCo versus -0.837776 in the existing Isaac audit, causing its
first q_target to differ as the policy observes a different state. This is not
an observation-builder equivalence failure: the previous Isaac replay proved
actor, routing, phase and q_target code equality for identical inputs.

Failure layer: **joint dynamics / joint-limit constraint response**. After the
FL calf target began pushing beyond the upper range, MuJoCo allowed 0.153460
rad actual penetration while neither that actuator nor any other actuator
saturated. PhysX's 20 s baseline had only 0.000160 rad maximum actual-limit
exceedance. The current evidence therefore excludes torque ceiling,
orientation/fall, and policy export as the primary layer; it does not justify
changing policy, reward, action scale, domain randomization, or retraining.

ROOT CAUSE OF ORIGINAL scale=1.0 FAILURE:
The deployment-only target-limit guard rejected Isaac's intentionally
unclipped q_target before publication, so the original stop was a safety
semantic mismatch rather than evidence of a physical fall.

SIM-TO-SIM STATUS:
PARTIAL

Requires retraining:
NO — the remaining demonstrated gap is simulator joint/constraint behavior;
no retraining conclusion is supported by this test.

Remaining REAL Go2 blockers:
1. REAL_BASE_LINEAR_VELOCITY_SOURCE_REQUIRED
2. REAL_IMU TODO_VERIFY_ON_ROBOT
3. REAL joint sign/zero TODO_VERIFY_ON_ROBOT
4. REAL LowCmd safety state machine TODO

## Integrity and machine-readable evidence

- Checkpoint SHA-256 unchanged:
  `0c22159ffabca993d689514402b066439d41cab55aea036a5bf184456464766e`.
- TorchScript hashes unchanged: swing
  `c7b448fb5160cbca80ee44a9bf0ceea93c71c9e9e933f45a4714af9842bb1c7f`,
  stance `c7d2cec00a4b6f5a43b494360d494b8383cce36fd4e6c84fbf60e10b119dede3`.
- `deploy/deploy_mujoco/deploy_mujoco.py` was not modified during this phase.
- Aggregate run record:
  `deploy_go2/mujoco_logs/training_equivalent_fullscale_20260901.json`.
- Controller summary:
  `deploy_go2/mujoco_logs/mujoco_policy_scale_100_training_equivalent_20s_20260901_summary.json`.
- Signed torque summary:
  `deploy_go2/torque_equivalence/torque_equivalence_summary.json`.
- Offline safety/runtime regression: 68/68 PASS.
