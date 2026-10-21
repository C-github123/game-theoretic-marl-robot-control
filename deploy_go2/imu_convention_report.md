# Go2 IMU convention audit

`SIM_IMU_CONVENTION = CONFIRMED`

`REAL_IMU_CONVENTION = TODO_VERIFY_ON_ROBOT`

The simulation result is based on controlled ground truth in the official
Unitree Go2 MuJoCo model, not on IDL field-name assumptions. All DDS traffic
used domain 1 on loopback (`lo`), with no viewer or joystick.

| Quantity | Official MuJoCo DDS result |
| --- | --- |
| LowState quaternion storage | `wxyz` |
| quaternion axes/sign | matches MuJoCo base orientation |
| LowState gyroscope | base/body-frame xyz, rad/s, matching axis and sign |
| policy quaternion input | explicit `wxyz -> xyzw` reorder |
| projected gravity | world `[0,0,-1]` inverse-rotated into base/body frame |
| real Go2 physical convention | `TODO_VERIFY_ON_ROBOT` |

## Controlled tests

`mujoco_sensor_validation.py` set the floating-base pose directly to upright,
positive/negative 0.35 rad roll, positive/negative 0.35 rad pitch, and positive
0.35 rad yaw. It then compared MuJoCo ground truth to official DDS LowState.
The maximum quaternion component error was `9.28995181e-09`; the maximum
projected-gravity error was `5.48681911e-09`.

The same test set each of MuJoCo's base angular velocity x/y/z components to
both `+0.7` and `-0.7` rad/s. LowState gyro matched every axis and sign with a
maximum error of `1.19209289e-08`. Accelerometer samples were also recorded for
all static poses, but acceleration is not part of the 54-D policy observation
and is not used to synthesize base linear velocity.

Raw evidence is in `mujoco_logs/mujoco_sensor_validation.csv`. The test prints
`SIM_SENSOR_VALIDATION_PASS` only when all quaternion, gyro and gravity checks
are below `1e-6`.

## Deployment conversion

```text
lowstate_wxyz = [w, x, y, z]
policy_xyzw   = [x, y, z, w]
projected_gravity = rotate_inverse(policy_xyzw, [0, 0, -1])
base_ang_vel_body = LowState.gyroscope
```

This is confirmed only for the official simulator bridge. Before any real
hardware use, collect passive measurements at known upright/roll/pitch poses,
verify gyro x/y/z signs and units, and determine any physical IMU-to-base fixed
transform. The simulation finding must not be treated as real-robot evidence.
