# Go2 motor mapping audit

Status: `SDK_MOTOR_ORDER_CONFIRMED`

The training/Isaac Gym order is read from the loaded asset order used by the
current project and recorded in `deploy_config.yaml`:

| Training index | Training DOF | SDK motor index | SDK constant |
| ---: | --- | ---: | --- |
| 0 | FL_hip_joint | 3 | FL_hip_joint |
| 1 | FL_thigh_joint | 4 | FL_thigh_joint |
| 2 | FL_calf_joint | 5 | FL_calf_joint |
| 3 | FR_hip_joint | 0 | FR_hip_joint |
| 4 | FR_thigh_joint | 1 | FR_thigh_joint |
| 5 | FR_calf_joint | 2 | FR_calf_joint |
| 6 | RL_hip_joint | 9 | RL_hip_joint |
| 7 | RL_thigh_joint | 10 | RL_thigh_joint |
| 8 | RL_calf_joint | 11 | RL_calf_joint |
| 9 | RR_hip_joint | 6 | RR_hip_joint |
| 10 | RR_thigh_joint | 7 | RR_thigh_joint |
| 11 | RR_calf_joint | 8 | RR_calf_joint |

Both index arrays are:

```text
training_to_sdk = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
sdk_to_training = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
```

Evidence is the installed official Unitree SDK2 Python repository at commit
`18b9ef8e57e69b73c5e9b301b8481fce16a44b9b`, file
`example/go2/low_level/unitree_legged_const.py`, lines 1-13. It defines motor
IDs 0-11 as FR, FL, RR, RL, with hip/thigh/calf within each leg.

`verify_motor_mapping.py --dry-run` checks an exact round trip. Its optional
`--interface` mode only subscribes to LowState and reports observed q ranges so
each joint can be moved manually, one at a time, on an appropriately secured
robot. It has no command publisher.

Remaining physical check: `JOINT_SIGN_AND_ZERO_OFFSET_TODO_VERIFY_ON_ROBOT`.
The SDK index names are confirmed, but the target robot still requires passive
confirmation of signs, zero offsets, static posture, limits, and calibration.

