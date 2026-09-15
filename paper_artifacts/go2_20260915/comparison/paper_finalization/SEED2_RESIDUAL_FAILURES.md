四场景失败均集中于相同的环境 ID 24、135，合计 2/512=0.390625%。全程事件数分别为 22、97、22、96，全部保留。两环境的首次失败均为第 6、7 个 measured step（约 0.12、0.14 秒）。每场景只有 2 次首次片段失败，其余为 reset 后再次失败；不是 22/97/22/96 个独立失败环境条件。

Push 首次施加在 zero-based step 100，即事件表第 101 步。20 次跌倒在此之前，2 次在之后（环境 24，第 106、122 步）。唯一失败的 push 恢复事件从 101 到 106 步；122 步的跌倒仍计入全程总数，但不是另一次失败恢复事件。Nominal 对应的晚两次跌倒在 106、121 步；这种相似不能证明 push 没有影响，也不能把 push 场景全部 22 次跌倒解释为 push 导致。

Command 首次切换在 zero-based step 50，即事件表第 51 步。首次失败都早于切换；后续事件的时间分类见下表。后续跌倒与切换时间重叠不等于切换是其原因。所有启动、重启和扰动后的跌倒仍保留在正式总数。

配置中 base 初始位置 z=0.42、quaternion=(0,0,0,1)，joint 默认角与 domain randomization 开关在四场景相同；randomize_friction=False、randomize_base_mass=False、observation noise=False。Nominal/push/command 地面静/动摩擦为 1/1；low-friction 为 0.35/0.30，所以四场景摩擦并非全部相同。保存的 robot shape friction 回读仅针对 env 0，不能冒称逐环境 24/135 的实际摩擦回读。没有证据将两环境解释为抽到特殊摩擦/质量随机化桶。

源码 reset_idx 调用 _reset_dofs 和 _reset_root_states，每次重新采样 joint default×Uniform(0.5,1.5)，以及六维基座速度 Uniform(-0.5,0.5)。固定地面和已创建 actor 属性不在该 reset 路径重新随机化；但关节和速度不是固定不变的初始扰动。相同 evaluation seed 与相同配置不足以证明失败环境实际初始样本逐值相同：详细 reset 前日志仅覆盖环境 0–15，未覆盖 24、135；未保存它们的完整初始 joint/root 状态或每次 reset RNG 快照。不进行仿真重放，因此这些值无法从现有记录确认。

结论限于：残余失败集中在本次评估同一小部分环境轨迹上，区别于 legacy Seed 1 全部 512 环境启动失败。不能确定哪个具体初始状态分量导致失败，不能据此断言两个环境对应跨场景完全相同的物理初始条件，也不能因只涉及两个环境而忽略反复失败。

原因计数与逐环境事件不可混同：nominal 总计 19 次正 roll、3 次 contact、0 次负 roll、0 次 pitch，但没有逐事件完整 signed-state 记录用于把每次原因精确分配到 env 24 或 135。projected-gravity-x RMS 不是 roll RMS，不能用于替代该缺失。

| scenario | environment_id | fall_count | first_fall_step | last_fall_step | first_episode_failures | post_reset_failures | min_failed_segment_steps | max_failed_segment_steps | first_push_step | falls_before_first_push | falls_at_or_after_first_push | first_command_switch_step | falls_before_first_switch | falls_at_or_after_first_switch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nominal | 24 | 14 | 6 | 121 | 1 | 13 | 5 | 15 | — | — | — | — | — | — |
| nominal | 135 | 8 | 7 | 67 | 1 | 7 | 5 | 16 | — | — | — | — | — | — |
| low_friction | 24 | 35 | 6 | 302 | 1 | 34 | 4 | 14 | — | — | — | — | — | — |
| low_friction | 135 | 62 | 7 | 490 | 1 | 61 | 4 | 14 | — | — | — | — | — | — |
| push_disturbance | 24 | 14 | 6 | 122 | 1 | 13 | 5 | 16 | 101.000000 | 12.000000 | 2.000000 | — | — | — |
| push_disturbance | 135 | 8 | 7 | 67 | 1 | 7 | 5 | 16 | 101.000000 | 8.000000 | 0.000000 | — | — | — |
| command_change | 24 | 36 | 6 | 295 | 1 | 35 | 4 | 14 | — | — | — | 51.000000 | 6.000000 | 30.000000 |
| command_change | 135 | 60 | 7 | 483 | 1 | 59 | 4 | 14 | — | — | — | 51.000000 | 6.000000 | 54.000000 |

证据：seed2_all_fall_events.csv、seed2_push_failed_recovery.csv、seed2_config_evidence.json；原源码 reset 方法见 /data1/tmp/masq_ours_kl_controlled_20260907_212446/source_snapshot/masq/legged_gym/envs/base/legged_robot.py:335。
