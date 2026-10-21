# Official Unitree MuJoCo MAPPO validation report

Overall result: `PARTIAL`.

The complete two-actor runtime is validated through policy scale 0.50. Scale
1.0 was stopped by a q-target URDF-limit violation and was not forced or
repeated, so full MAPPO locomotion is `FAIL` rather than being overstated.

## Audited installation and isolation

| Item | Result |
| --- | --- |
| Unitree MuJoCo root | `/data/xiuze_xia/jingwen/unitree_mujoco` |
| Unitree MuJoCo commit | `4134cb5dc7ff1ba7f484deda48b5274b58694519` |
| Python | 3.8.20 (`unitree_rl`) |
| MuJoCo | 3.2.3 |
| SDK2 Python | 1.0.1, commit `18b9ef8e57e69b73c5e9b301b8481fce16a44b9b` |
| robot/scene | official Go2 `unitree_robots/go2/scene.xml` |
| headless | PASS; no viewer, `DISPLAY`, or joystick setup |
| physics | 0.005 s, approximately 200 Hz |
| DDS isolation | fixed domain 1, interface `lo`; no runtime override |
| real LowCmd | disabled and unimplemented |

The official repository remained clean. The package's headless wrapper uses
the official `UnitreeSdk2Bridge` but does not call the official viewer or
joystick entrypoint. It asserts the official actuator order before stepping.

## DDS, mapping and sensor results

- read-only cross-process probe: 400 fresh LowState samples at 165.260 Hz;
- LowState includes 12 q/dq values, quaternion, gyro and accelerometer;
- actuator/SDK order: FR, FL, RR, RL, hip/thigh/calf within each leg;
- SDK-to-training-to-SDK round-trip maximum error: exactly `0`;
- controlled IMU validation: `SIM_IMU_CONVENTION = CONFIRMED`;
- quaternion maximum error: `9.28995181e-09`;
- gyro axis/sign maximum error: `1.19209289e-08`;
- projected-gravity maximum error: `5.48681911e-09`;
- simulator SportModeState velocity: xyz world frame, m/s, maximum test error
  `0`; the adapter inverse-rotates it to the policy body frame.

See `imu_convention_report.md`, `base_velocity_report.md`,
`motor_mapping_report.md` and `mujoco_logs/mujoco_sensor_validation.csv`.

## Position hold and gradual MAPPO tests

All passing tests used command `[0.3,0,0]`, the extracted lower bound of the
training distribution. The policy ran at 50 Hz, while an independent process
published simulator LowCmd at 500 Hz. Every passing policy scale ran 250 policy
rows (5 s requested), and hold ran 500 rows (10 s requested).

| Test | Status | Policy Hz | LowCmd Hz | LowState Hz | min height m | max abs roll rad | max abs pitch rad | inference p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default hold 10 s | PASS | 49.9996 | 499.9712 | 167.9434 | 0.3093 | 0.00002 | 0.06797 | 0 |
| scale 0.05 | PASS | 49.9293 | 494.1381 | 178.7635 | 0.3117 | 0.01124 | 0.06422 | 5.0809 |
| scale 0.10 | PASS | 49.9889 | 499.0874 | 176.5523 | 0.3123 | 0.02512 | 0.04462 | 7.3340 |
| scale 0.25 | PASS | 49.9994 | 500.0298 | 173.9109 | 0.3073 | 0.02683 | 0.03479 | 4.9634 |
| scale 0.50 | PASS | 49.9993 | 499.9176 | 172.7558 | 0.2886 | 0.04267 | 0.09676 | 4.0823 |
| scale 1.00 | FAIL | 49.8949 | 0.0 | 179.3488 | 0.3123 | 0 | 0 | 3.7513 |

No passing test recorded NaN/Inf, fall or safety failure. Full q ranges and
action ranges are retained in the corresponding JSON summaries.

The scale-1 run ended after 38 policy rows with
`SafetyViolation: q target exceeds URDF joint limits`. In that particular run,
the simulator was held at its home keyframe while waiting for the first
command, and the q-target guard failed before the LowCmd process published;
therefore its measured LowCmd rate is correctly 0.0 and no invalid target was
sent. This is a safe pre-actuation failure, not a successful full-scale
locomotion test. The CSV version recorded only the generic failure text, so the
specific offending joint is not claimed without evidence.

## Two-actor routing

`mujoco_routing_audit.py` extracted the first 25 rows (one 0.5 s gait period)
from the scale-0.25 run and retained each leg's swing, stance and routed
hip/thigh/calf actions. Results:

```text
ROUTING_AUDIT_PASS rows=25 period_s=0.5
stance_threshold=0.55 smoothing_window=0.04
weight_error=0 route_error=0
diagonal_phase_error=0 opposite_phase_error=0
```

This confirms FL/RR are in phase, FR/RL are in phase, and the diagonals differ
by 0.5 phase in the actual logged runtime.

## Safety and timing limitations

Offline tests explicitly reject stale state, NaN policy output, q targets
outside URDF limits, excessive orientation and three consecutive inference
deadline misses. During simulation, a violation disables normal policy output
and selects the default-pose/damping fallback.

The official messages expose no usable source timestamps, so exact cross-topic
sample synchronization cannot be proven. Local monotonic receive timestamps
and a 100 ms freshness bound are used. These are simulation thresholds only;
real-robot thresholds remain `TODO_VERIFY_ON_ROBOT`.

## Evidence files

- `mujoco_logs/mujoco_hold.csv` and `_summary.json`;
- `mujoco_logs/mujoco_policy_scale_005.csv` through `_100.csv`, with summaries;
- `mujoco_logs/mujoco_routing_period.csv`;
- `mujoco_logs/mujoco_sensor_validation.csv`.
