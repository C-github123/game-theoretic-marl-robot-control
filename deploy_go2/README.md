# Go2 真机准备与只读检查

本目录保存双角色 MAPPO 的 CPU 推理、54 维观测构建、步态路由、电机映射、目标关节限幅、只读 SDK2 状态采集，以及 B750 预检查工具。

**当前没有真机 LowCmd 控制实现。随包默认模型未通过全幅仿真安全验证，不能据此直接驱动真机。** 真机基座速度来源、IMU 坐标约定、关节符号与零点、硬件保护与控制服务切换仍需验证或实现。

## 安装与离线检查

从仓库根目录执行，参考环境为 Python 3.8、CPU PyTorch：

```bash
python -m pip install -r deploy_go2/requirements.txt
python deploy_go2/offline_test.py
python deploy_go2/verify_motor_mapping.py --dry-run
python deploy_go2/verify_deployment_joint_safety.py
python -m deploy_go2.b750_precheck.exit_verifier /tmp/go2_exit_verification
```

这些检查使用随包模型，不需要训练 checkpoint 或 Isaac Gym。离线检查通过只表示相应软件检查通过，不表示硬件控制已验证。`SafetySupervisor` 的阈值用于仿真。

## 真机只读状态

先安装可选的 SDK2 依赖，并按 SDK2 官方说明配置 CycloneDDS：

```bash
python -m pip install -r deploy_go2/requirements-sdk2.txt
python deploy_go2/state_probe.py --interface eth0 --samples 100
python deploy_go2/verify_motor_mapping.py --interface eth0 --samples 100
```

将 `eth0` 替换为连接目标机器人的实际网卡。这两个入口只订阅 domain 0 的 `rt/lowstate`，不发布控制命令。LowState 不包含满足本策略要求的基座线速度；不能用零值替代。

`b750_precheck/shadow_reader.py` 是另一个需要显式目标配置的只读入口。它校验目标身份、网卡、DDS domain 和授权有效期；配置字段以该脚本的 `validate()` 为准。

## 模型与版本

`policies/policy_swing.pt` 与 `policies/policy_stance.pt` 是随包默认模型，输入 54 维、输出 12 维。来源为修正后三 seed 实验的 seed 3、iteration 3000，checkpoint SHA256 为：

```text
0c22159ffabca993d689514402b066439d41cab55aea036a5bf184456464766e
```

`deploy_config.yaml` 保留原始训练路径及来源哈希作为溯源信息；离线推理从本目录读取配置和策略，不依赖这些历史绝对路径。`FILE_SHA256.json` 记录本次复制的原始文件哈希。

**B750 工具不会把默认策略变成经过验证的 B750 模型。** `policy_core.py` 使用调用者提供的 package；`target_timing.py` 还需要单独准备的 `root/package` 和三个历史仿真轨迹（可通过 `sources_json` 指定）。本次没有附带 B750 专用模型或轨迹，不能直接用默认策略声称重现 B750 验证。

## 验证记录与范围

附带的 `*_report.md`、诊断文档及两个 JSON 摘要是历史记录，包含全幅策略失败结果。文档中引用的原始 CSV、NPZ、MuJoCo 场景和本地路径没有随包上传；报告中的仿真命令属于历史流程。本目录不包含 MuJoCo 控制入口、仿真资产或原始日志。

`b750_precheck/exit_verifier.py` 只验证本地模拟门控，不能证明真实硬件停机能力。完整真机控制还需要状态估计、标定、CRC/watchdog 与硬件安全状态机。
