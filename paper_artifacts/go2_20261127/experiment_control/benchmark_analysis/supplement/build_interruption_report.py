"""Write an explicit incomplete report after the GPU OOM stop gate."""
import collections
import json
from pathlib import Path
import statistics

from common import HERE, read_csv, read_json, sha, verify_protocol, verify_evaluation_source
from build_report import METHODS, number, table


def main():
    protocol=verify_protocol();verify_evaluation_source()
    audit=read_json(HERE/"interruption.json")
    assert audit["status"]=="INCOMPLETE_STOPPED_AFTER_GPU_OOM"
    inventory=read_csv(HERE/"task_inventory_at_stop.csv")
    repro=read_json(HERE/"repro_check/summary.json")
    push=read_json(HERE/"push_check.json")
    registration=read_json(HERE/"registration.json")
    events=[json.loads(line) for path in sorted(HERE.glob("scheduler_formal_*.jsonl")) for line in path.read_text().splitlines()]
    starts=[r for r in events if r["kind"]=="START"]
    successful=[r for r in events if r["kind"]=="EXIT" and r["exit_code"]==0]
    lines=["# 补充评测报告：GPU OOM 后停止，尚未完成","",
        "本补充实验是在看过主评测结果后设计的；推扰档位在运行前固定，未根据结果调整。","",
        "**状态：280/384 个正式任务成功；1 个失败；3 个被队列停止逻辑中断；100 个未启动。尚缺 104 个成功结果，不能交付完整 n=8 的统计结论。**","",
        "2026-11-19 21:20:04（Asia/Shanghai），GPU 6 上 PPO seed 6 / Low friction 在创建环境时发生 CUDA out of memory，随后报告 illegal memory access，退出码为 1。队列立即停止派发，只终止了本次队列自己的其余 3 个任务。没有操作他人的进程，没有删除、覆盖或重跑结果。","",
        "## 1. 方案封存与代码保护","",
        "方案于 `%s` (UTC) 封存，早于四项复现检查和所有正式评测。运行期间各次启动/完成均校验 SHA256；停止后的审计再次确认三个方案文件及冻结评测代码未修改，没有 protocol_v2 修订。"%registration["sealed_at"]]
    table(lines,["文件","SHA256"],[(name,"`"+value+"`") for name,value in registration["hashes"].items()])
    lines.extend(["评测扩展源码清单：`evaluation_source_freeze.json`，SHA256：`%s`。原评测脚本没有修改，新副本与原脚本的差异见 `evaluate_vs_primary.diff`。"%sha(HERE/"evaluation_source_freeze.json"),"",
        "停止后已独立重算全部 %d 个成功任务，并核对 %d 个既有 checkpoint、训练日志/配置、主评测结果及原分析文件的哈希，均一致。原 `_analysis/report.md` 未覆盖。证据：`interruption.json`、`completed_validation_at_stop.csv`、`protected_inputs.json`。"%(audit["independent_completed_result_checks"],audit["protected_files_unchanged"]),"",
        "## 2. 固定方案与指标","",
        "正式任务固定为 64 run × 6 条件：Nominal、Low friction、Command change (v3)、push_x1.5、push_x2.0、push_x2.5。每任务 512 envs、1500 policy steps、评测 seed=1、model_3000.pt；checkpoint 归一化器冻结，随机推扰、随机摩擦及观测噪声关闭。旧 x1.0 结果保留用于最终强度图，不正式重跑。"])
    table(lines,["推扰档位","vx 幅度 (m/s)","vy 幅度 (m/s)"],[(name,level["vx"],level["vy"]) for name,level in protocol["pushes"]["levels"].items()])
    lines.extend(["每 2 s 覆盖一次平面根速度，共 14 次，先 (-vx,+vy)，再 (+vx,-vy)，交替。档位在运行前固定，未做试跑选档。", "",
        "Roll 代理 RMS=sqrt(mean(projected_gravity_y²))，pitch 代理与主评测相同。真实 roll/pitch 使用 xyzw 四元数，外禀 XYZ，等价内禀 ZYX，R=RzRyRx，单位 rad。使用 `unified_retrain_src/legged_gym/utils/isaacgym_utils.py:11-30`，与 SciPy 的欧拉角顺序通过 CPU 测试验证。", "",
        "新增姿态指标在每个 policy step 物理推进后、reset_idx 前采样，含终止瞬间。每个 episode 的最大 |roll| 和 |pitch| 在 `episode_posture.csv.gz` 保存；右删失 episode 明确标记。", "",
        "实际终止规则见 `unified_retrain_src/legged_gym/envs/base/legged_robot.py:118-124`：|roll| >0.8 rad，|pitch| >1.0 rad，指定 base body 接触力范数 >1.0，episode_length_buf >1502 为超时。超时不算摔倒；互斥优先级固定为 timeout > base contact > roll > pitch > other，同时保存重叠 flags 和 roll-only。具体接触对方刚体未找到：原判定仅读取 base 合接触力，不能进一步断言是哪一个接触对象。", "",
        "新恢复定义要求连续 50 步同时满足跟踪误差 <0.25 m/s、roll/pitch 代理绝对值均 <0.25；每次推扰的窗口为 100 步。时间含 50 步确认期。摔倒或完整窗口未恢复为失败；超时及观测截断为删失。成功率=成功/(成功+失败)，成功恢复时间只对成功事件求均值，零成功记未定义。`sustained_recovery_events.csv.gz` 是新定义，旧 `recovery_events.csv` 仅用于审计，不混用。", "",
        "MASQ/PPO 的 q_t 诊断不适用，没有补造归一化器状态。全部八个训练 seed 保留，包括训练末段偏低的 MASQ seed 2、7。保留的 Proposed seed 1 使用 bf19abf，接受此前核心训练文件一致、差异仅限启动/队列代码的审计结论；其新式 allocation guard 记录仅覆盖至 iteration 500。", "",
        "## 3. 必须的复现检查","",
        "Proposed seed 1 和 MASQ seed 1 的 Nominal、Push x1.0 共四项复现全部通过。共有指标、fall 数及 episode 数均精确相等，全部差值为 0；这些结果仅用于复现，不进入正式统计。"])
    table(lines,["方法","条件","字段","主评测","复现","差值"],[(METHODS[r["method"]],r["condition"],c["metric"],number(c["primary"],12),number(c["supplement"],12),number(c["difference"])) for r in repro["completed"] for c in r["comparisons"]])
    lines.extend(["完整比较：`repro_check/summary.json`。预登记容差为绝对 1e-12、相对 1e-10，计数要求精确；没有调整容差。", "",
        "## 4. 实际推扰幅度检查","",
        "首个正式任务固定为 Proposed seed 1 / push_x2.5，用于幅度核验，通过后才展开其他任务。以下 env 0/1/2 的写入和 simulator refresh 读回值均符合 ±3.0、±1.5 m/s。"])
    table(lines,["零起点 step","指定速度 [vx,vy]","写入后 (env 0/1/2)","刷新后 (env 0/1/2)"],[(s["step"],s["requested"],s["after_write"],s["after_simulator_refresh"]) for s in push["samples"]])
    lines.extend(["证据：`push_check.json`。每个已完成推扰任务的四个采样时刻也已独立核验。所有已完成 Low friction 任务的地面及 robot shape 摩擦为 0.30，且关闭 randomize_friction。", "",
        "## 5. 运行覆盖与中断明细"])
    statuses=("COMPLETED","FAILED","INTERRUPTED_BY_QUEUE_STOP","NOT_STARTED")
    table(lines,["方法","成功","失败","被队列中断","未启动"],[(METHODS[m],*[sum(r["method"]==m and r["status"]==s for r in inventory) for s in statuses]) for m in protocol["methods"]])
    table(lines,["方法","Seed","条件","状态","GPU","退出码"],[(METHODS[r["method"]],r["seed"],r["condition"],r["status"],r["gpu"],r["exit_code"] or "未记录；调度器终止并 wait") for r in inventory if r["status"] in statuses[1:3]])
    lines.extend(["完整 384 项清单：`task_inventory_at_stop.csv`。已完成结果全部保留，失败和中断目录原样保留，尚未启动目录没有创建。", "",
        "## 6. OOM 证据与处理","",
        "GPU 6 最初仅剩 256 MiB，未启用。首次加入队列时间 `%s`；之后有 %d 个任务正常完成。失败任务启动前可用显存为 %d MiB，高于实测峰值 %d MiB + 2048 MiB 的 %d MiB 门槛，因此当时按规则允许启动。"%(audit["first_gpu6_start"],audit["gpu6_successful_tasks"],audit["failed_task_free_before_mib"],audit["measured_peak_mib"],audit["required_free_mib"]),"",
        "失败日志最早错误是 Isaac Gym PhysX 的 `Gym cuda error: out of memory`，随后出现 invalid resource handle 和 illegal memory access。错误发生在环境初始化阶段，尚未生成 scenario_result.json。", "",
        "故障后 nvidia-smi 显示 GPU 6 又被其他进程占用约 48 GB，可用显存回落到 256 MiB。这与共享显存在启动后被重新占用相符，但没有逐毫秒分配轨迹，不能断言完整的因果时序。启动前可用显存检查不等于预留显存。没有接触或终止该进程。", "",
        "按 OOM 后报告的要求，本轮保持停止，没有自动重试。调度器 finally 只对自己 Popen 创建的未结束进程 terminate/wait（必要时 kill/wait），主调度进程已退出；审计的 GPU 进程列表确认全部本次评测 PID 已不在 GPU 上。", "",
        "失败日志：`runs/unified_retrain/single_agent_ppo/seed_6/eval_supplement/low_friction/eval.log`。原始调度证据：`scheduler_formal_20261119_193035.jsonl`。审计时的 GPU 状态和进程列表完整保存在 `interruption.json`。"])
    table(lines,["GPU","成功任务数","成功任务耗时中位数 (s)","实测峰值 (MiB)"],[(g,len(group),number(statistics.median(r["seconds"] for r in group)),max(r["peak_gpu_memory_mib"] for r in group)) for g in ("2","3","5","6") for group in [[r for r in successful if r["gpu"]==g]] if group])
    disk=read_json(HERE/"disk_update.json")
    lines.extend(["初始输出保守估算 %.9f GB，首个 x2.5 后更新 %.9f GB；停止后实际新增 %.9f GB，/data 剩余 %.9f GB。没有因磁盘空间而停止。"%(protocol["resources"]["disk_estimate_bytes"]/1e9,disk["estimated_bytes"]/1e9,audit["total_new_bytes"]/1e9,audit["data_free_bytes"]/1e9),"",
        "## 7. 统计和图的状态","",
        "未运行正式描述统计或假设检验，没有从 280 个完成任务中挑选子集得出结论。Proposed 的摔倒是否主要由 roll 超限触发，目前不作正式回答。强度曲线、终止原因分布和所有次要终点表均待 384 个任务齐备后生成，图路径目前未生成。", "",
        "已实现待运行脚本 `analyze.py`、`build_report.py`、`verify_final.py`。分析单位固定为训练 seed，n=8；Welch 95% CI、12870 种分组的双侧精确置换、Hedges g。主要终点 Holm 族 42 项；全部补充比较的全局族 672 项。任何未定义的条件性恢复时间保留缺失状态，不填 0、不删除该 run。", "",
        "全局 672 项族与精确双侧 p 最小值 2/12870 共同使可达最小全局 Holm p 为约 0.10443，因此全局族不可能在 0.05 显著；这是固定方案的功效限制，不能据此推断等效。主要族 42 项仍可达到显著。", "",
        "## 8. 复现与继续工作的边界","",
        "全部实际 shell 命令见 `commands.md`，384 项正式参数见 `eval_commands.txt`。以下命令从仓库根目录执行，Python 为 `/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python`：", "",
        "```bash",
        "python -B runs/unified_retrain/_analysis/supplement/register_protocol.py",
        "python -B runs/unified_retrain/_analysis/supplement/test_metrics.py",
        "python -B runs/unified_retrain/_analysis/supplement/run_supplement.py prepare",
        "python -B runs/unified_retrain/_analysis/supplement/run_supplement.py repro",
        "python -B runs/unified_retrain/_analysis/supplement/run_supplement.py formal",
        "python -B runs/unified_retrain/_analysis/supplement/audit_interruption.py",
        "python -B runs/unified_retrain/_analysis/supplement/build_interruption_report.py",
        "```", "",
        "上述生成命令拒绝覆盖已有文件，不能在当前目录直接重复启动旧队列。当前只读重算命令为 `python -B runs/unified_retrain/_analysis/supplement/analyze.py --validate-completed`；进度可读 `status.py` 或 `interruption.json`。", "",
        "若继续，需要保留当前故障证据，为 1 个失败和 3 个中断任务明确新的尝试输出路径，另跑 100 个未启动任务；成功的 280 个无需重跑。新的运行安排应先另存变更记录。若改动封存方案，须按约定新建 protocol_v2.* 并保留 v1；不得静默改写原文件。本报告也应保留，完整报告使用新文件名。", "",
        "## 9. 局限性","",
        "本补充实验是在看过主评测结果后设计的；推扰档位在运行前固定，未根据结果调整。当前数据不完整，不能作为完整补充实验的统计结论。", "",
        "固定评测 seed、固定交替根速度覆盖、30 s 观测以及 n=8 限制外推性。姿态只在 policy step 采样，子步峰值可能漏采；平均观测 episode 长度受右删失影响；成功恢复时间是条件性指标。终止 flags 可共现，互斥优先级不能证明唯一原因。旧 x1.0 缺少新的联合归因和持续恢复定义，不能补造对应指标。", "",
        "本次 OOM 表明共享 GPU 的可用显存检查存在启动后的竞争窗口，即使启动前满足峰值加 2 GiB 余量也不能保证后续显存一直可用。", ""])
    with (HERE/"report.md").open("x") as stream:
        stream.write("\n".join(lines))
    print(json.dumps(dict(status=audit["status"],report=str(HERE/"report.md"),counts=audit["counts"]),ensure_ascii=False))


if __name__=="__main__":
    main()
