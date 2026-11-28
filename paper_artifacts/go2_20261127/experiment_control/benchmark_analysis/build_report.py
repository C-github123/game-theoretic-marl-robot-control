"""Render the final report from verified seed-level CSV files; preserve the step-one report."""
import collections
import csv
import datetime
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
METHODS=("proposed_zero_sum","cooperative","same_sign","reversed","one_sided","asymmetric","masq_baseline","single_agent_ppo")
CONDITIONS=("nominal","low_friction","push_disturbance","command_change")
CN={"nominal":"Nominal","low_friction":"Low friction","push_disturbance":"Push","command_change":"Command change",
    "velocity_tracking_error":"速度跟踪误差","pitch_rms":"pitch 代理 RMS","roll_rms":"roll RMS","foot_slip":"足端滑移",
    "falls_per_100_episodes":"摔倒/100 episodes","recovery_success_rate":"推扰恢复成功率","mean_survival_seconds":"平均观测存活时间"}


def read(name):
    with (HERE/name).open() as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value in (None,""):
        return "未找到"
    return "%.6g"%float(value)


def status(value):
    return {"OK":"有效","NOT_FOUND":"未找到","NOT_APPLICABLE":"不适用"}.get(value,value)


def estimate(row,prefix=""):
    if row.get(prefix+"mean") in (None,""):
        return status(row.get(prefix+"status",row.get("status","NOT_FOUND")))
    return number(row[prefix+"mean"])+" ± "+number(row[prefix+"std"])


def table(headers,rows):
    return "\n| "+" | ".join(headers)+" |\n| "+" | ".join("---" for _ in headers)+" |\n"+"".join("| "+" | ".join(str(v) for v in row)+" |\n" for row in rows)+"\n"


def main():
    metadata=json.loads((HERE/"statistics_manifest.json").read_text())
    assert metadata["completed_evaluations"]==256
    assert (HERE/"report_step1_20261119.md").exists()
    if (HERE/"report_completed.md").exists():
        raise SystemExit("Refusing to overwrite a completed report")
    summary=read("descriptive_statistics.csv")
    contrasts=read("proposed_comparisons.csv")
    paired=read("low_friction_paired.csv")
    old_new=read("old_new_comparison.csv")
    ranks=read("rank_changes.csv")
    validation=read("evaluation_validation.csv")
    measurement=json.loads((HERE/"single_task_measurement.json").read_text())
    disk=json.loads((HERE/"disk_estimate.json").read_text())
    runtime=json.loads((HERE/"runtime_probe.json").read_text())
    schedule=[]
    for path in sorted(HERE.glob("scheduler_*.jsonl")):
        schedule.extend(json.loads(line) for line in path.read_text().splitlines())
    exits=[r for r in schedule if r["kind"]=="EXIT" and "/eval/" in r["output"]]
    starts=[r for r in schedule if r["kind"]=="START" and "/eval/" in r["output"]]
    assert len(exits)==len(starts)==256 and all(r["exit_code"]==0 for r in exits)
    assert set(r["gpu"] for r in starts)<={"2","3","5","6"}
    first=min(datetime.datetime.fromisoformat(r["time"]) for r in starts)
    last=max(datetime.datetime.fromisoformat(r["time"]) for r in exits)
    by={(r["method"],r["condition"],r["metric"]):r for r in summary}
    text="# 64 组统一重训练：完整评测与统计报告\n\n"
    text+="生成时间："+datetime.datetime.now().isoformat(timespec="seconds")+"，Asia/Shanghai。全部 8 种方法 × 8 个训练 seed × 4 个条件，256 份评测完成。没有训练、删除 checkpoint、改动训练源码或覆盖旧评测结果。\n\n"
    eligible=[r for r in contrasts if r["status"]=="OK"]
    significant=[r for r in eligible if float(r["holm_global_p"])<.05]
    better=sum(r["proposed_direction"]=="better" for r in significant)
    worse=sum(r["proposed_direction"]=="worse" for r in significant)
    text+="**结果概览：** 全部 %d 项可计算的 Proposed 对照中，全局 Holm 校正后 %d 项显著较好、%d 项显著较差、%d 项不显著。这里是比较项的计数，不是独立样本数，也不据此宣称总体优胜。所有方法始终保留预定的 8 个训练 seed。\n\n"%(len(eligible),better,worse,len(eligible)-len(significant))
    text+="Proposed 在 Push 下的摔倒数为 **"+estimate(by[("proposed_zero_sum","push_disturbance","falls_per_100_episodes")])+" /100 episodes**。旧消融为 31.4317 ± 17.3926（n=5），旧主实验为 0 ± 0（n=3）；本报告分别对照，未混合这两套历史数据。\n\n"
    text+="Low friction 的地面和机器人形状实际摩擦均已核验为 0.30；旧主实验机器人形状仍为 1.0，新旧物理条件有差异。指标字段方面，roll RMS 未找到，pitch_rms 是无量纲投影重力代理，平均存活时间是包含右删失尾段的平均观测时长。\n\n"
    text+="## 1. 完整性与已接受例外\n\n"
    text+="64 个完成标记和最终 checkpoint 哈希匹配；384 个预期 checkpoint 可加载，迭代编号正确；所有组使用 analytic_kl_v1、3000 iterations、save_interval=500。同方法去除 seed 和输出路径后的配置一致。详见 [integrity.csv](integrity.csv)、[完整第 1 步报告备份](report_step1_20261119.md)。原审计表中的 16 个 BLOCKED 是当时严格归一化器门槛的历史记录，已由用户明确接受为例外，不代表训练失败。\n\n"
    text+="MASQ 不使用 q_t，checkpoint 不含 prog_rms/pose_rms；PPO 关闭 q_t，这两个对象保持真实初始状态。运行时检查和全部正式评测均验证了各自正常加载，没有补造状态，相关 q_t 诊断统一为**不适用**，见 [q_diagnostics_status.csv](q_diagnostics_status.csv)。其余六种方法从各自 checkpoint 恢复两个归一化器，逐字段比较相同，并验证整个评测期间冻结不变。策略权重和 checkpoint 也未变。\n\n"
    text+="### 保留的 Proposed seed 1\n\n"
    text+="该组使用旧 commit `bf19abf9681af35f47e20cce54e2700bfce796bb`，其他 63 组使用 `c09a9b473d669b6109c4de14283b01e0169262c4`。奖励、算法、网络、runner、KL controller、归一化器 helper 和机器人资源逐文件相同；有效配置与其他 Proposed seed 一致，实际系数为 stance +1、swing -1，归一化器已训练且有限。版本差异涉及启动/CLI 系数传递、队列管理及检查接入，不改变 Proposed 的奖励或优化路径。旧清单 80 个文件相同、5 个修改，新清单增加 2 个检查/恢复文件，见 [源码差异](retained_source_changes.diff)。\n\n"
    text+="审计记录范围须准确区分：该组已有旧式 `checks/q_iterations.jsonl` 和 checkpoint_500 检查，覆盖到 iteration 500；新式 allocation_startup/allocation_latest guard 未在这个旧 run 中执行。后 63 组的新 guard 到 iteration 3000。用户已接受其等价保留，不重跑。末 100 次平均回报为 **59.33870051**，位于其他 7 个 seed 的范围 **[59.31649051, 59.97416884]** 内；逐组数字见 [training_seed_metrics.csv](training_seed_metrics.csv)。\n\n"
    text+="全部 seed 保留，包括 MASQ seed 2 和 seed 7。它们训练末段回报分别约 47.0763 和 41.6124，episode 长度约 829.5224 和 769.6432，均不用于删样本或选择 checkpoint。训练诊断不作为论文评测结果。\n\n"
    training={(r["method"],r["metric"]):r for r in read("training_method_summary.csv")}
    text+="以下为各 run 末 100 次迭代均值，再跨 8 个 seed 计算均值 ± SD；仅作训练失败诊断。\n"
    text+=table(["方法","回报","episode 长度","每迭代秒数"],
        [[method]+[estimate(training[(method,metric)]) for metric in ("reward","episode_length","iteration_seconds")] for method in METHODS])
    text+="## 2. 协议、摩擦与运行资源\n\n"
    text+="Command change 在新结果产生前固定选择 **v3**。旧主实验 comparison/eval 的 6 份 Command change 结果以及旧消融 evaluation_command_v3 的 30 份记录均为 `command-change-v3.0.0`。另外三个条件使用冻结 v2。旧 evaluation_v2 的 30 份 Command change 因没有实际切换曾被明确判无效，本次未混入旧对照。检索位置、逐文件字段和排除依据见 [protocol_audit.json](protocol_audit.json)。\n\n"
    text+="旧文件检索范围包括 paper_exports/go2_20260915 的 comparison/eval、tables、paper_finalization，paper_exports/github_sync 的对应导出，以及 github_release/game-theoretic-marl-robot-control/runs/reward_allocation_full_20260827_211633 的 evaluation_v2、evaluation_final、evaluation_command_v3。github_release/.../paper_artifacts 路径未找到，未据此猜测数据。\n\n"
    text+="[dry-run 全命令](eval_commands.txt) 共 256 条，最终 model_3000.pt、512 envs、1500 个测量步、评测 seed=1。policy dt 约 0.02 s，测量时长约 30 s，episode cap=1502 steps。Command change 有 29 次全局切换、14848 个环境切换事件。Push 每 2 s 覆盖写入平面根速度，vx 在 ±1.2 m/s 交替、vy 为反向 ±0.6 m/s，共 14 次；每个方法相同。关闭随机推扰、随机摩擦与观测噪声。这里的 push 是速度重置，不是额外施加的力。\n\n"
    text+="### 低摩擦运行时检查\n\n"
    material=[]
    for r in runtime["checks"]:
        p=r["physics"]
        material.append([p["method"],p["scenario"],p["ground"]["static_friction"],p["ground"]["dynamic_friction"],
                         number(p["robot_friction_min"]),number(p["robot_friction_max"]),p["randomize_friction"]])
    text+=table(["方法","条件","地面静摩擦","地面动摩擦","形状最小摩擦","形状最大摩擦","randomize_friction"],material)
    text+="实际通过 `gym.get_actor_rigid_shape_properties` 读取全部 512 个环境的机器人碰撞形状，并打印 env 0、1、2 的四个足端形状。完整原始打印在 [friction_check.txt](friction_check.txt)，结构化记录在 [runtime_probe.json](runtime_probe.json)。Low friction 地面静/动摩擦和足端实际浮点值约 0.3000000119，均在 1e-6 容差内。随后 64 份正式 Low friction 的 physics.json 也全部复核通过；没有仅依赖配置值来声称生效。\n\n"
    text+="### 显存、耗时和磁盘\n\n"
    text+="首个完整任务在 GPU 2 用时 **%s s**，nvidia-smi 每约 0.5 s 采样的独立进程峰值 **%s MiB**，包含 PhysX 的进程显存，不仅是 Torch 张量。它是采样峰值，极短瞬时峰值可能未捕获，因此额外保留 2048 MiB。首测三卡同速估算约 **%.2f 小时**，共享 GPU 3 的负载使这一估计存在不确定性。\n\n"%(number(measurement["seconds"]),measurement["peak_gpu_memory_mib"],measurement["three_gpu_total_seconds_estimate"]/3600)
    text+="按用户后续明确授权，共用 GPU 2、3、5 上的现存工作负载，每卡同一时间仅一个我们的任务。GPU 6 每次候选启动前检查空闲显存，门槛至少为当前测得峰值加 2048 MiB。没有终止、暂停或改变其他进程；GPU 3 较慢不作为终止依据。\n\n"
    resource=[]
    for gpu in ("2","3","5","6"):
        group=[r for r in exits if r["gpu"]==gpu]
        resource.append([gpu,len(group),number(statistics.mean(r["seconds"] for r in group)) if group else "未运行",
                         max((r["peak_gpu_memory_mib"] for r in group),default=0)])
    text+=table(["GPU","完成任务数","平均任务秒数","采样最大进程显存 MiB"],resource)
    if not any(r["gpu"]=="6" for r in starts):
        text+="GPU 6 整个队列未满足门槛，未在其上启动任务；初始空闲仅 256 MiB。\n\n"
    text+="首个任务开始至最终完成的墙钟跨度为 %.2f 小时（包含首测和正式队列之间的等待），正式进程运行数据见 scheduler_*.jsonl。全部 256 个子进程 exit code=0，未发生 OOM。\n\n"%((last-first).total_seconds()/3600)
    text+="评测前按历史每条件最大完整输出加倍、每结果另加 1 MiB，估算 **%.3f GB**，低于 5 GB 停止线。最终 256 份输出实际 **%.3f GB**。方法目录原本就通过软链接位于 /data1，未迁移或复制 checkpoint；分析文件在 /data。调度器持续检查累计输出和剩余空间，禁止输出达到 5 GB 或剩余空间低于 3 GB 时继续。详见 [disk_estimate.json](disk_estimate.json)。\n\n"%(disk["conservative_estimate_GB"],metadata["result_bytes"]/1e9)
    text+="## 3. 指标定义与统计方法\n\n"
    text+="**独立分析单位是训练 seed，n=8。** 连续指标先在每个 run 内聚合全部 512 env × 1500 steps；episode 和恢复事件先在 run 内聚合，不作为独立样本。已从 per_step_metrics.csv、per_episode_results.csv、recovery_events.csv 独立重算并核对汇总 JSON。\n\n"
    text+=table(["指标","字段/定义","限制"],[
        ["速度跟踪误差","velocity_tracking_error，平面速度误差 L2 的环境步均值，m/s","采样顺序保持冻结协议"],
        ["pitch RMS","pitch_rms=sqrt(mean(projected_gravity_x^2))","无量纲姿态代理，不是 pitch 角度 RMS"],
        ["roll RMS","未找到","检查汇总、逐步记录及评测源码；不以少量诊断采样替代"],
        ["足端滑移","foot_slip，stance mask 内足端平面世界速度均值，m/s","保持冻结协议的 stance mask 定义"],
        ["摔倒/100 episodes","100 × fall_event_count / episode_count","分母包括右删失尾段，time limit 不计摔倒"],
        ["恢复成功率","success/(success+failure)","仅 Push；100 步窗口内跟踪误差 <0.25 m/s 且投影重力 x 的绝对值 <0.25；censored 不入分母"],
        ["平均存活时间","mean_episode_length × policy_dt_seconds","平均观测 episode 时长，包括右删失尾段；不是无偏真实生存期估计或首次摔倒时间"]])
    text+="描述统计用样本 SD（ddof=1）和 t(7) 的双侧 95% CI，不人为裁剪到物理边界。比较的差值为 Proposed 减另一方法，CI 为未调整的 Welch t 95% CI。双侧精确置换检验枚举 C(16,8)=12870 个标签分配，包含原分配，不另加伪计数；并列统计量按 ≥ 计入。Hedges' g 使用合并样本标准差和 df=14 的精确 Gamma 小样本修正；合并方差为 0 时记未定义，不伪造 g=0。\n\n"
    text+="全零摔倒或全部达到观测上限时，seed 样本 SD 为零，所要求的 t 区间会退化成点。这仅描述本次 8 个 seed 的观测，不证明真实摔倒风险为零，也不能外推超过 30 s 的生存性能。\n\n"
    text+="Holm 两种范围同时报告：(1) 同一指标跨 4 条件 × 7 对比，通常 28 项，恢复率仅 Push 的 7 项；(2) 所有实际可计算指标、条件、对比合并，共 **%d 项**。roll 未找到及非 Push 恢复率不进入校正。各项完整 p 值保留，不只展示显著项；95%% Welch CI 未作多重比较调整。\n\n"%metadata["global_holm_tests"]
    text+="## 4. 描述统计\n\n每格为均值 ± 样本 SD；方括号为 95% CI。数值单位见上表。全部原始 seed 数字：[seed_metrics.csv](seed_metrics.csv)。完整长表：[descriptive_statistics.csv](descriptive_statistics.csv)。\n"
    shown=("velocity_tracking_error","pitch_rms","foot_slip","falls_per_100_episodes","recovery_success_rate","mean_survival_seconds")
    for condition in CONDITIONS:
        text+="\n### "+CN[condition]+"\n"
        display=[]
        for method in METHODS:
            cells=[method]
            for metric in shown:
                r=by[(method,condition,metric)]
                cells.append(estimate(r)+( " ["+number(r["ci_low"])+", "+number(r["ci_high"])+"]" if r["status"]=="OK" else ""))
            display.append(cells)
        text+=table(["方法"]+[CN[k] for k in shown],display)
    text+="所有方法 × 条件的 roll RMS 均为**未找到**，在长表中逐行保留该状态。\n\n"
    text+="## 5. Proposed 对其他七种方法\n\n"
    text+="下表方向：跟踪误差、pitch 代理、滑移、摔倒的负差有利于 Proposed；恢复率与观测存活时间的正差有利。显著性结论使用全局 Holm p<0.05，另提供同指标 Holm 值。完整可复算表：[proposed_comparisons.csv](proposed_comparisons.csv)。\n"
    contrast_rows=[]
    for r in contrasts:
        if r["status"]!="OK":
            contrast_rows.append([CN[r["condition"]],CN[r["metric"]],r["other_method"],status(r["status"]),"","","","",status(r["status"])])
            continue
        interval=number(r["difference"])+" ["+number(r["welch_ci_low"])+", "+number(r["welch_ci_high"])+"]"
        effect=number(r["hedges_g"]) if r["hedges_g"] else "未定义（零方差）"
        conclusion="不显著"
        if float(r["holm_global_p"])<.05:
            conclusion="Proposed 显著较好" if r["proposed_direction"]=="better" else "Proposed 显著较差"
        contrast_rows.append([CN[r["condition"]],CN[r["metric"]],r["other_method"],interval,number(r["permutation_p"]),
                              number(r["holm_within_metric_p"]),number(r["holm_global_p"]),effect,conclusion])
    text+=table(["条件","指标","对比方法","均值差 [Welch 95% CI]","精确 p","Holm 同指标 p","Holm 全局 p","Hedges g","全局校正结论"],contrast_rows)
    text+="## 6. 低摩擦是否实际产生差异\n\n"
    text+="每个方法在同一训练 seed 上配对，差值 Low friction 减 Nominal；CI 是配对差的 t(7) 95% CI，双侧精确符号翻转检验枚举 2^8=256，另报告这 16 项的 Holm 校正。预先定义“几乎无均值差别”为绝对相对均值变化 <1%，只是描述性标记，不代表等效性已被证明；不显著也不等于相同。\n"
    text+="该配对精确检验的最小双侧 p 值是 2/256=0.0078125；16 项 Holm 校正的首个门槛为 0.05/16=0.003125，所以这套额外的配对 Holm 检验无法产生 p<0.05 的结论。这是 n=8 下检验分辨率的限制。原始配对 p 值、未调整区间和变化幅度全部保留，不把额外校正后的不显著解释为物理材料未生效。\n"
    text+=table(["方法","指标","Nominal 均值","Low 均值","配对差 [95% CI]","变化 %","配对精确 p","Holm(16) p","<1% 标记"],
        [[r["method"],CN[r["metric"]],number(r["nominal_mean"]),number(r["low_mean"]),
          number(r["mean"])+" ["+number(r["ci_low"])+", "+number(r["ci_high"])+"]",number(r["relative_change_percent"]),
          number(r["paired_permutation_p"]),number(r["holm_16_p"]),"几乎无均值变化" if r["nearly_unchanged_under_1pct"]=="True" else "超过 1%"] for r in paired])
    text+="运行时材料检查与性能差异分别报告：材料确实设为 0.30 并不保证所有策略所有指标都显著改变。完整表：[low_friction_paired.csv](low_friction_paired.csv)。\n\n"
    text+="## 7. 新旧结果对照\n\n"
    text+="旧主实验来自 `paper_exports/go2_20260915/comparison/eval/{ours,masq}_analytic_kl_v1/seed_{1,2,3}/.../scenario_result.json`，每方法 n=3；旧消融来自 github_release/.../evaluation_v2/per_run_results.csv 的前三条件及 evaluation_command_v3/per_run_results.csv 的 Command change，每方法 n=5。新结果统一 n=8，使用新 checkpoint、冻结训练归一化器和实际低摩擦材料；不能将新旧变化单独归因于一个因素。字段级来源：[old_seed_metrics.csv](old_seed_metrics.csv)。\n\n"
    text+="另外，从 `paper_exports/go2_20260915/comparison/paper_finalization/paper_source_audit.csv` 追溯到 `/data1/tmp/xiuze_xia/game-theoretic-marl-robot-control/reward_allocation_full_20260827_211633/additional_baselines_v1/`。其 evaluation 下找到 PPO 的 5 seeds × 4 条件原始 JSON，Command change 也为 v3，另三条件为 v2；记为 old_additional 单独比较。同期 legwise_cooperative_mappo 是历史 MASQ-style 适配，保留原名和原始数字，未经确认实现一致不映射为当前 MASQ；文中的 Cooperative 复用旧消融，不重复计数。来源、协议和已发表表格的数值核对见 [old_additional_audit.json](old_additional_audit.json)、[old_additional_seed_metrics.csv](old_additional_seed_metrics.csv)。\n\n"
    text+="旧主表 `main_comparison_summary.csv` 的 fall_event_frequency_percent 用环境步作分母，不可直接与每百 episode 摔倒数并列。本报告从旧原始 scenario_result 的 falls_per_100_episodes 提取相同定义。旧 Proposed 在 Push 下：消融 **31.431723 ± 17.392619 /100 episodes（n=5）**，主实验 **0 ± 0（n=3）**；两者确为不同训练结果集合，而不是同一组结果。\n\n"
    push_new=by[("proposed_zero_sum","push_disturbance","falls_per_100_episodes")]
    text+="本次 Proposed 的 Push 摔倒数为 **"+estimate(push_new)+" /100 episodes（n=8）**。"+("仍为零，保持旧主实验的零摔倒描述，但不再出现旧消融的较高均值。" if float(push_new["mean"])==0 else "不再支持旧主实验的零摔倒描述；与旧消融的差异见下表，不能将两套旧结果混为一组。")+"\n\n"
    text+="旧主实验 Low friction 的实际 `physics_and_events.json` 显示地面静摩擦约 0.35、动摩擦约 0.30，而机器人形状摩擦仍为 1.0（例如 comparison/eval/ours_analytic_kl_v1/seed_1/low_friction）。本次地面静/动摩擦和机器人形状都设为 0.30，因此新旧 Low friction 物理条件不完全相同。不能把旧结果差异小直接解释为在本次低摩擦条件下同样稳健。旧消融是否保存同等的形状运行时检查未找到，未以主实验记录代替它的证据。\n\n"
    selected=[r for r in old_new if r["old_status"]=="OK"]
    text+=table(["旧数据集","方法","条件","指标","旧 n","旧均值 ± SD","新 n","新均值 ± SD","新减旧"],
        [[r["dataset"],r["method"],CN[r["condition"]],CN[r["metric"]],r["old_n"],estimate(r,"old_"),r["new_n"],estimate(r,"new_"),number(r.get("new_minus_old"))] for r in selected])
    text+="未找到/不适用的旧字段和缺失方法也在完整对照表 [old_new_comparison.csv](old_new_comparison.csv) 中保留，未从其他不匹配实验补值。\n\n"
    text+="### 排名发生变化的项\n\n排名只在同一旧数据集与新实验共同存在的方法集合内比较；并列采用最小名次。以下是均值的描述性变化，不是跨历史数据集的显著性检验。所有未变项也保存在 [rank_changes.csv](rank_changes.csv)。\n"
    changed=[r for r in ranks if r["changed"]=="True"]
    text+=table(["旧数据集","条件","指标","方法","旧排名","新排名","共同方法数"],
        [[r["dataset"],CN[r["condition"]],CN[r["metric"]],r["method"],r["old_rank"],r["new_rank"],r["common_method_count"]] for r in changed])
    text+="## 8. 图\n\n每图显示 8 个 seed 的点、均值和未调整的 95% t CI；同时保存 PNG/PDF。roll RMS 无完整字段，不作图。非 Push 条件的恢复率不适用，不作图。\n\n"
    text+="\n".join("- ["+Path(p).name+"]("+p+"), [PDF]("+str(Path(p).with_suffix(".pdf"))+")" for p in metadata["figure_paths"])+"\n\n"
    text+="## 9. 异常、处理与复现\n\n"
    text+="当前 64 个训练日志无严重异常；历史磁盘满导致 supervisor 退出的记录保留，见第 1 步报告。评测开始前发现现有 Pillow 10.4 与 NumPy 1.20 导入不兼容，在 `_analysis/dependency_overlay` 隔离安装 Pillow 9.5.0，保留共享 Conda 环境、NumPy、Torch 和评测源码。初次沙箱网络连接和 nvidia-smi 被限制，经授权沙箱外重试成功。没有为此改动评测算法，也没有补造归一化器。\n\n"
    text+="256 个正式子进程无报错，全部 validation.json 为 PASS；每份指标已独立重算。[evaluation_validation.csv](evaluation_validation.csv) 给出完整性、行数、哈希和体积。评测源码未修补，因此没有评测算法 diff；新增调度脚本的 GPU 3 安排变更前版本另存为 run_evaluation.before_gpu3_20261119.py。所有启动命令在 scheduler_*.jsonl，探索/准备/统计命令见 [commands_step2_3.md](commands_step2_3.md)，第 1 步命令在 [commands_executed.md](commands_executed.md)。\n\n"
    text+="日志中的 torch.meshgrid indexing 弃用警告出现在 %d 份评测中；没有将这类警告误记为运行失败。256 份 source_manifest 完全一致，实际推扰时刻和速度已逐份核对。\n\n"%sum(r["meshgrid_warning"]=="True" for r in validation)
    text+="解释器统一为 `/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python`。新增脚本运行方式如下，产生输出的命令使用独占创建；已有结果时不要原地重跑或删除结果。\n\n```bash\n"
    text+="PY=/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python\n"
    text+="A=runs/unified_retrain/_analysis\n"
    text+="\"$PY\" -B \"$A/prepare_evaluation.py\"\n\"$PY\" -B \"$A/run_evaluation.py\" probe\n\"$PY\" -B \"$A/run_evaluation.py\" measure\n\"$PY\" -B \"$A/run_evaluation.py\" run\n\"$PY\" -B \"$A/import_old_additional.py\"\n\"$PY\" -B \"$A/seed_statistics.py\"\n\"$PY\" -B \"$A/analyze_evaluation.py\" --validate-only\n\"$PY\" -B \"$A/analyze_evaluation.py\"\n\"$PY\" -B \"$A/build_report.py\"\n```\n\n"
    text+="调度脚本把隔离 Pillow 路径置于 PYTHONPATH，并设置 Isaac Gym 库路径和各卡缓存。首次 probe/measure 只用 GPU 2；正式 run 使用授权的 2、3、5，6 按显存门槛加入，不启动训练。直接运行 runtime_probe.py 需要同样的运行环境，建议通过调度脚本。\n\n"
    text+="只读查看进度：`python -B runs/unified_retrain/_analysis/evaluation_status.py`。最终文件/训练输入哈希核验：`python -B runs/unified_retrain/_analysis/verify_final.py`（final_verification.json 存在时拒绝覆盖）。重新计算统计可用 `python -B runs/unified_retrain/_analysis/analyze_evaluation.py --output runs/unified_retrain/_analysis/recompute_NEW`，保留原结果。以上 python 均指前述 unitree_rl 解释器。\n\n"
    text+="watchdog 已在第 1 步先备份再仅删除目标 cron 条目；备份路径 `/home/xiuze_xia/crontab_backup_20261119_152841.txt`，其他文件未删除。\n"
    with (HERE/"report_completed.md").open("x") as stream:
        stream.write(text)
    # The immutable first-stage report is preserved before replacing the requested report entry point.
    with (HERE/"report.md").open("w") as stream:
        stream.write(text)
    print("Wrote report.md and report_completed.md; step-one backup retained")


if __name__=="__main__":
    main()
