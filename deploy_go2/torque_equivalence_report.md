# Training-equivalent MuJoCo torque report

Overall: **PASS**. Maximum applied-torque error: `0 Nm`.

Isaac source: `new/mappo_zero/resources/robots/go2/urdf/go2.urdf`, each calf
joint `<limit effort="35.55">`. Isaac loads this URDF from
`legged_gym/envs/go2/go2_config.py` and copies the asset DOF `effort` property
to `self.torque_limits` in `legged_gym/envs/base/legged_robot.py`.

MuJoCo source: official `unitree_robots/go2/go2.xml`, knee default
`<motor ctrlrange="-45.43 45.43">`. The SDK bridge computes PD into
`mj_data.ctrl`; MuJoCo applies the actuator `ctrlrange` saturation.

Training-equivalent scene: `/data/xiuze_xia/jingwen/unitree_rl_gym/deploy_go2/mujoco_training_equivalent/scene_training_equivalent.xml`.
The robot XML differs only at the knee motor ctrlrange; copied mesh assets are byte-identical.

| joint | Isaac limit | original MuJoCo | training-equivalent MuJoCo | observed negative | observed positive | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| FL_hip_joint | 23.70 | 23.70 | 23.70 | -23.700000000 | 23.700000000 | PASS |
| FL_thigh_joint | 23.70 | 23.70 | 23.70 | -23.700000000 | 23.700000000 | PASS |
| FL_calf_joint | 35.55 | 45.43 | 35.55 | -35.550000000 | 35.550000000 | PASS |
| FR_hip_joint | 23.70 | 23.70 | 23.70 | -23.700000000 | 23.700000000 | PASS |
| FR_thigh_joint | 23.70 | 23.70 | 23.70 | -23.700000000 | 23.700000000 | PASS |
| FR_calf_joint | 35.55 | 45.43 | 35.55 | -35.550000000 | 35.550000000 | PASS |
| RL_hip_joint | 23.70 | 23.70 | 23.70 | -23.700000000 | 23.700000000 | PASS |
| RL_thigh_joint | 23.70 | 23.70 | 23.70 | -23.700000000 | 23.700000000 | PASS |
| RL_calf_joint | 35.55 | 45.43 | 35.55 | -35.550000000 | 35.550000000 | PASS |
| RR_hip_joint | 23.70 | 23.70 | 23.70 | -23.700000000 | 23.700000000 | PASS |
| RR_thigh_joint | 23.70 | 23.70 | 23.70 | -23.700000000 | 23.700000000 | PASS |
| RR_calf_joint | 35.55 | 45.43 | 35.55 | -35.550000000 | 35.550000000 | PASS |

The test requested `+/-200 Nm` using the same PD expression as the SDK bridge
(`kp=20`, `kd=0.5`, `dq_target=0`, `tau_ff=0`). It then called MuJoCo
forward dynamics and checked `actuator_force`, `qfrc_actuator`, and the model's
joint-actuator-force sensor for every joint and both signs.
