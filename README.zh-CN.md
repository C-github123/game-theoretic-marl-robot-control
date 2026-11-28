# Unitree Go2 博弈式多智能体强化学习

## Go2 奖励分配实验（2026-11-27，当前版本）

[代码快照、分析计划、逐种子结果和分析脚本](paper_artifacts/go2_20261127/README.md)

每种方法 20 个训练种子、事先固定假设的对比中，本方法把低摩擦地面（摩擦系数 0.30）的跌倒率从每百回合 23.2 降到 4.4（相对同样两个策略的合作训练）。强推力下没有可靠差异。这批实验取代下面 2026-09-15 的三种子对比：种子更多，低摩擦条件同时设置地面和机器人的摩擦系数，请以十一月的结果为准。仓库根目录的代码仍是早先发布的版本，十一月实验使用的冻结源码在 `paper_artifacts/go2_20261127/source_snapshot/`。

[MASQ-style 四腿 baseline 对比与超参数 sensitivity 汇总](docs/ADDITIONAL_EXPERIMENTS_zh.md)：含四场景对比、最终训练 reward、完整三种子统计及性能取舍。

## Go2 论文实验（2026-09-15，已被取代）

[实验、表格和图](paper_artifacts/go2_20260915/README.md) · [完整论文压缩包与最终模型](https://github.com/C-github123/game-theoretic-marl-robot-control/releases/tag/go2-paper-20260915)

统一 analytic-KL 的三种子 MASQ-style 四腿协作 baseline 对比，以及 q_scale / kappa / q_clip 的七配置 sensitivity。引用表格前请阅读指标口径和实验限制。


[English](README.md)

本仓库提供 Unitree Go2 双角色 MAPPO 的训练、播放、评估和指标检查代码，仿真平台为
NVIDIA Isaac Gym。

## 视频展示

GIF 预览会自动播放。点击预览可打开完整 MP4 视频。

| 正常行走 | 低摩擦行走 |
|---|---|
| [![正常行走](media/demos/normal_walk.gif)](https://raw.githubusercontent.com/C-github123/game-theoretic-marl-robot-control/main/media/demos/normal_walk.mp4) | [![低摩擦行走](media/demos/low_friction.gif)](https://raw.githubusercontent.com/C-github123/game-theoretic-marl-robot-control/main/media/demos/low_friction.mp4) |
| 推力扰动 | 速度指令切换 |
| [![推力扰动](media/demos/push_disturbance.gif)](https://raw.githubusercontent.com/C-github123/game-theoretic-marl-robot-control/main/media/demos/push_disturbance.mp4) | [![速度指令切换](media/demos/command_change.gif)](https://raw.githubusercontent.com/C-github123/game-theoretic-marl-robot-control/main/media/demos/command_change.mp4) |

## 1. 环境要求

- Linux
- Python 3.8–3.10
- NVIDIA GPU 和与 CUDA 匹配的 PyTorch
- 单独安装 NVIDIA Isaac Gym Preview 4

本仓库不包含 Isaac Gym。运行仿真前，请把 Isaac Gym 安装到同一个 Python 环境中。

## 2. 安装项目

```bash
git clone https://github.com/C-github123/game-theoretic-marl-robot-control.git
cd game-theoretic-marl-robot-control

python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Go2 的 URDF 和 mesh 应位于：

```text
resources/robots/go2/
```

请在仓库根目录运行命令，确保模型资源和日志路径能够正确解析。

## 3. 运行离线检查

以下检查不启动 Isaac Gym，用于验证奖励路由和 MAPPO 更新：

```bash
python tests/test_mappo_integration_offline.py
python tests/test_rmarl_rewards_offline.py
```

## 4. 短训练测试

```bash
python legged_gym/scripts/train_mappo.py \
  --task=go2_mappo \
  --headless \
  --max_iterations=5 \
  --experiment_name=demo_go2_mappo \
  --run_name=smoke \
  --seed=1 \
  --adv-q-scale=0.0015 \
  --q-kappa=0.20 \
  --q-clip=0.03 \
  --zero-sum-warmup-iter=80 \
  --zero-sum-ramp-end-iter=140
```

训练输出写入 `logs/`，该目录默认不会进入 Git。

## 5. 启动三 seed 训练

启动器会依次训练 Cooperative 和 game-theoretic 两种配置：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_paper_3seed.sh
```

可按需要覆盖 Python、GPU、实验名和输出目录：

```bash
PYTHON_BIN=/path/to/python \
CUDA_VISIBLE_DEVICES=1 \
EXP_NAME=my_go2_runs \
OUT_DIR="$PWD/experiments/my_go2_runs" \
bash scripts/train_paper_3seed.sh
```

## 6. 播放 checkpoint

将 checkpoint 放在 `logs/<experiment>/<run>/` 目录，然后启动 Isaac Gym viewer：

```bash
python legged_gym/scripts/play_mappo.py \
  --task=go2_mappo \
  --experiment_name=rough_go2_mappo_main3seed_fixed \
  --load_run=May23_22-05-04_zero_sum_q0015_s3_3000 \
  --checkpoint=3000
```

播放脚本还会将 swing 和 stance policy 导出到所选实验的 `exported/policies/` 目录。

## 7. 运行评估

完整评估启动器使用 [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md) 中的 checkpoint 目录结构。
把 checkpoint 放到对应路径后运行：

```bash
OUT_DIR="$PWD/experiments/evaluation" \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/eval_paper_3seed.sh
```

也可以单独运行某个场景：

```bash
python legged_gym/scripts/eval_mappo_robustness.py \
  --task=go2_mappo \
  --headless \
  --experiment_name=rough_go2_mappo_main3seed_fixed \
  --load_run=May23_22-05-04_zero_sum_q0015_s3_3000 \
  --checkpoint=3000 \
  --eval-scenario=push \
  --eval-out="$PWD/experiments/evaluation/single_run.csv" \
  --eval-run-label=demo
```

可用场景为 `low_friction`、`push` 和 `command_change`。

## 8. 检查自己的指标文件

指标工具接收用户提供的 tuning summary、评估 CSV 和成对 scalar history，不依赖仓库内置实验结果。

```bash
python scripts/audit_metric_calculations.py --help
python scripts/audit_metric_calculations.py tuning-t90 --help
python scripts/audit_metric_calculations.py group-stats --help
python scripts/audit_metric_calculations.py nominal --help
```

## 目录结构

```text
legged_gym/          Go2 环境和训练、播放、评估入口
rsl_rl_marl/         双角色 MAPPO 实现
resources/           机器人 URDF 和 mesh
scripts/             训练、评估和指标工具
tests/               离线检查
media/demos/         README 轻量演示视频
```

## 许可证

仓库遵循上游 Unitree 项目的 BSD 3-Clause 许可证。重新分发第三方资源或依赖前，请查看
[`LICENSE`](LICENSE)、[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 和 `licenses/`。

## Go2 真机准备

[部署资料与检查说明](deploy_go2/README.md)：包含 CPU 双策略、观测与路由、电机映射和 SDK2 只读检查。真机电机控制尚未实现，随包默认策略仍有全幅仿真失败记录。
