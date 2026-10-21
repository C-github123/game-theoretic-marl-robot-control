# Base linear velocity audit

`SIM_BASE_LINEAR_VELOCITY = CONFIRMED`

`REAL_BASE_LINEAR_VELOCITY_SOURCE_REQUIRED`

## Training contract

Isaac Gym exposes floating-base world linear velocity at
`root_states[:, 7:10]`. Training computes:

```text
base_lin_vel_body = quat_rotate_inverse(base_quat_xyzw,
                                        root_states[:, 7:10])
observation[0:3] = 2.0 * base_lin_vel_body
```

The policy therefore requires synchronized three-axis base/body-frame velocity
in m/s, before the observation scale of 2.0. It must never be replaced by zero
or by integrated raw accelerometer data.

## Official Unitree MuJoCo result

The official simulator bridge's `rt/sportmodestate.velocity` was compared with
MuJoCo ground truth under controlled base velocity `[1,0,0]` m/s:

- yaw 0: DDS world velocity `[1,0,0]`; body velocity `[1,0,0]`;
- yaw +90 degrees: DDS world velocity `[1,0,0]`; inverse rotation gives body
  velocity approximately `[0,-1,0]`;
- maximum DDS-versus-ground-truth error: `0` in the test.

Thus, in this official MuJoCo bridge only, the three components are xyz world
linear velocity in m/s. `MujocoDDSClientTransport` explicitly rotates this
world vector into the policy base frame using the LowState quaternion. The
signal is accepted only as `SIMULATION_GROUND_TRUTH_BASE_VELOCITY`; it is not a
real-hardware estimator contract.

The official LowState/SportModeState messages used here contain no usable
source timestamp, and the simulator's LowState tick remained zero. Exact
source-sample synchronization cannot therefore be proven. The adapter bounds
LowState freshness and the selected SportModeState local monotonic receive age
to 100 ms. This is an explicit simulation latency limitation, not a claim of
hardware-grade synchronization.

## Real Go2 blocker

LowState has no base linear velocity. Although SportModeState has a velocity
field, official Unitree documentation notes that SportModeState is unavailable
after the built-in motion-control service is disabled for low-level control.
It is therefore explicitly rejected as the final real low-level velocity
solution.

One real, timestamped source must be integrated and independently validated:

- Go2 onboard state estimator / odometry, if available in the intended mode;
- visual-inertial odometry (VIO);
- an external state estimator;
- motion capture.

Acceptance requires frame, xyz signs, m/s units, clock alignment, latency,
filtering/reset behavior and world-to-base rotation validation. Until that
exists, real policy inference remains blocked by
`REAL_BASE_LINEAR_VELOCITY_SOURCE_REQUIRED`.
