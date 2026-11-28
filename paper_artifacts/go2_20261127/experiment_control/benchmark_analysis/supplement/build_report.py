"""Render the complete supplemental report from audited, seed-level outputs."""
import collections
import datetime
import json
import math
from pathlib import Path
import statistics

from common import HERE, read_csv, read_json, sha, verify_protocol, verify_evaluation_source, write_json

LABELS={
    "velocity_tracking_error":"速度跟踪误差 (m/s)",
    "pitch_proxy_rms":"Pitch 代理 RMS", "roll_proxy_rms":"Roll 代理 RMS",
    "roll_angle_rms_rad":"真实 roll RMS (rad)", "pitch_angle_rms_rad":"真实 pitch RMS (rad)",
    "foot_slip":"足端滑移 (m/s)", "falls_per_100_episodes":"摔倒数 /100 observed episodes",
    "mean_observed_episode_seconds":"平均已观测 episode 长度 (s)",
    "episode_max_abs_roll_mean_rad":"每 episode 最大 |roll| 的均值 (rad)",
    "episode_max_abs_pitch_mean_rad":"每 episode 最大 |pitch| 的均值 (rad)",
    "termination_roll_per_100_episodes":"Roll 互斥终止 /100 episodes",
    "termination_pitch_per_100_episodes":"Pitch 互斥终止 /100 episodes",
    "termination_base_contact_per_100_episodes":"Base 接触互斥终止 /100 episodes",
    "termination_other_per_100_episodes":"其他互斥终止 /100 episodes",
    "termination_timeout_per_100_episodes":"超时 /100 episodes",
    "recovery_success_rate":"持续恢复成功率 (0-1)",
    "recovery_time_success_mean_seconds":"成功事件恢复时间 (s)",
}
METHODS={"proposed_zero_sum":"Proposed","cooperative":"Cooperative","same_sign":"Same sign",
    "reversed":"Reversed","one_sided":"One sided","asymmetric":"Asymmetric","masq_baseline":"MASQ","single_agent_ppo":"PPO"}
CONDITIONS={"nominal":"Nominal","low_friction":"Low friction","command_change":"Command change (v3)",
    "push_x1.5":"Push x1.5","push_x2.0":"Push x2.0","push_x2.5":"Push x2.5"}
HIGHER={"recovery_success_rate","mean_observed_episode_seconds"}


def number(value,digits=6):
    return "未定义" if value in (None,"") else format(float(value),".%dg"%digits)


def event_count(value):
    count=float(value)
    assert math.isfinite(count) and count>=0 and count.is_integer()
    return int(count)


def table(lines,headers,rows):
    def escape(value):
        return str(value).replace("|","\\|").replace("\n"," ")
    lines.extend(["","| "+" | ".join(map(escape,headers))+" |","| "+" | ".join("---" for _ in headers)+" |"])
    lines.extend("| "+" | ".join(map(escape,row))+" |" for row in rows)
    lines.append("")


def descriptive(row):
    if row["status"]=="NOT_APPLICABLE":
        return "不适用"
    if row["mean"]=="":
        return "未定义 (n=0/8)"
    suffix="" if row["n"]=="8" else " (n=%s/8)"%row["n"]
    return "%s ± %s [%s, %s]%s"%(number(row["mean"]),number(row["std"]),number(row["ci_low"]),number(row["ci_high"]),suffix)


def verdict(row,family):
    if row["status"]!="OK":
        return "不可检验，见缺失项"
    if float(row["holm_"+family+"_p"])>=.05:
        return "不显著"
    diff=float(row["difference"])
    favorable=diff>0 if row["metric"] in HIGHER else diff<0
    return "Proposed 较好" if favorable else "Proposed 较差"


def comparison_table(lines,rows,primary=False):
    headers=["条件","指标","对照","Proposed - 对照","Welch 95% CI","精确 p"]
    if primary:
        headers.append("Holm 主要 (42)")
    headers.extend(["Holm 全局 (672)","Hedges g","结论"])
    output=[]
    for r in rows:
        cells=[CONDITIONS[r["condition"]],LABELS[r["metric"]],METHODS[r["other_method"]],number(r.get("difference")),
            "[%s, %s]"%(number(r.get("welch_ci_low")),number(r.get("welch_ci_high"))),number(r.get("permutation_p"))]
        if primary:
            cells.append(number(r.get("holm_primary_p")))
        cells.extend([number(r.get("holm_global_p")),number(r.get("hedges_g")),verdict(r,"primary" if primary else "global")])
        output.append(cells)
    table(lines,headers,output)


def events(pattern):
    return [json.loads(line) for p in sorted(HERE.glob(pattern)) for line in p.read_text().splitlines()]


def main():
    protocol=verify_protocol();verify_evaluation_source()
    complete=read_json(HERE/"completion.json");assert complete["status"]=="PASS" and complete["tasks"]==384
    manifest=read_json(HERE/"statistics_manifest.json");assert manifest["status"]=="PASS"
    registration=read_json(HERE/"registration.json")
    summary=read_csv(HERE/"descriptive_statistics.csv")
    lookup={(r["method"],r["condition"],r["metric"]):r for r in summary}
    primary=read_csv(HERE/"primary_comparisons.csv");secondary=read_csv(HERE/"secondary_comparisons.csv")
    reasons=read_csv(HERE/"termination_seed_counts.csv")
    legacy=read_csv(HERE/"legacy_x1_termination_counts.csv")
    intensity=read_csv(HERE/"push_intensity_seed_values.csv")
    seed_rows=read_csv(HERE/"seed_metrics.csv")
    repro=read_json(HERE/"repro_check/summary.json")
    formal_events=events("scheduler_formal_*.jsonl")+events("scheduler_resume_*.jsonl");repro_events=events("scheduler_repro_*.jsonl")
    starts=[e for e in formal_events if e["kind"]=="START"]
    exits=[e for e in formal_events if e["kind"]=="EXIT" and e["exit_code"]==0]
    repro_starts=[e for e in repro_events if e["kind"]=="START"]
    assert len(starts)==388 and len(exits)==384 and len({e["output"] for e in exits})==384
    assert complete["original_retained"]==280 and complete["resumed"]==104
    assert not list(HERE.glob("protocol_v2.*")),"Report protocol amendments explicitly before proceeding"
    lines=["# 统一重训练补充评测报告","",
        "本补充实验是在看过主评测结果后设计的；推扰档位在运行前固定，未根据结果调整。","",
        "384/384 个正式任务已有成功结果：原 280 个结果保留，剩余 104 个在 GPU 0 单任务队列完成。历史上有 1 个 OOM 失败、3 个队列中断，旧输出均移动归档后重跑一次。8 种方法、每种 8 个训练 seed 全部保留；四个复现任务不纳入正式统计。", "",
        "## 1. 预登记与运行顺序","",
        "方案封存时间：`%s` (UTC)。首个复现任务：`%s`；首个正式任务：`%s`；最后退出：`%s`，后三者均为 Asia/Shanghai。"%
        (registration["sealed_at"],repro_starts[0]["time"],starts[0]["time"],exits[-1]["time"]),"",
        "每次启动和任务结束均校验方案及评测代码 SHA256。运行开始前方案已经封存，运行期间未改动，没有 v2 修订；最终校验见 `final_verification.json`。"]
    table(lines,["文件","SHA256"],[(name,"`"+value+"`") for name,value in registration["hashes"].items()])
    lines.extend(["评测扩展、调度及指标代码在复现任务前冻结，文件清单见 `evaluation_source_freeze.json`，其 SHA256 为 `"+sha(HERE/"evaluation_source_freeze.json")+"`。",
        "原评测脚本没有修改；新副本的改动见 `evaluate_vs_primary.diff`。受保护的训练输入、主评测结果与原报告逐文件校验记录见 `protected_inputs.json` 和 `final_verification.json`。","",
        "所有任务使用 model_3000.pt、512 envs、1500 policy steps、评测 seed=1、冻结 checkpoint 归一化器；随机摩擦、随机推扰和观测噪声关闭。MASQ/PPO 的 q_t 诊断不适用，没有补造状态。",
        "Nominal、Low friction 和 Command change 使用主评测相同设置，其中 Command change 固定 v3，另两项沿用 v2。Low friction 地面静/动摩擦和所有机器人 shape 摩擦均为 0.30，每份 `physics.json` 已核验。",
        "保留的 Proposed seed 1 使用旧 commit bf19abf；已接受其核心训练文件与新版本一致、差异限于启动和队列代码的审计结论，新式 allocation guard 记录仅覆盖至 iteration 500。MASQ seed 2、7 训练末段偏低，仍全部保留。","",
        "## 2. 复现与推扰幅度检查","",
        "四个复现任务全部通过，共有指标及 episode/fall 整数计数逐项精确相等。预登记容差为连续值绝对 1e-12、相对 1e-10，计数要求精确相等，实际差值全部为 0。"])
    table(lines,["方法","条件","指标","主评测","复现","差值"],[(METHODS[r["method"]],r["condition"],c["metric"],number(c["primary"],12),number(c["supplement"],12),number(c["difference"])) for r in repro["completed"] for c in r["comparisons"]])
    push=read_json(HERE/"push_check.json");assert push["status"]=="PASS"
    lines.extend(["完整结果：`repro_check/summary.json`。推扰幅度检查复用首个正式 Proposed seed 1 / push_x2.5 任务，检查通过后才展开其他正式任务。","",
        "每次直接覆盖平面根速度，不施加持续力；每 2 s 一次，方向序列先 (-vx,+vy)，然后 (+vx,-vy)，交替，共 14 次。以下是 env 0、1、2 三者一致的写入值及 simulator refresh 后的读回值："])
    table(lines,["零起点 step","指定 [vx,vy] m/s","写入后 (env 0/1/2)","刷新后 (env 0/1/2)"],[(s["step"],s["requested"],s["after_write"],s["after_simulator_refresh"]) for s in push["samples"]])
    lines.extend(["完整证据：`push_check.json`。其余正式推扰任务也保存四个时刻的 `push_samples.json` 并逐项验证。", "",
        "## 3. 指标与统计口径","",
        "连续指标先在每个 run 内汇总为一个数，再对 8 个训练 seed 统计。RMS 先求 run 内均方根，不能把 512 env 或 episode 当作独立训练样本。描述统计为均值 ± 样本 SD，方括号为 t 分布 95% CI，n=8；CI 未裁剪到物理范围。", "",
        "Roll 代理为 sqrt(mean(projected_gravity_y²))；pitch 代理为 sqrt(mean(projected_gravity_x²))。真实角度使用 xyzw 四元数，外禀 XYZ，等价内禀 ZYX，R=Rz(yaw)Ry(pitch)Rx(roll)，单位 rad。复用 `unified_retrain_src/legged_gym/utils/isaacgym_utils.py:11-30`，CPU 测试与 SciPy 的该顺序一致。", "",
        "新姿态数据在每个 policy step 的物理推进完成后、reset_idx 前采集，包含终止瞬间。逐 episode 最大 |roll|、|pitch| 保存在 `episode_posture.csv.gz`，描述表报告每个 run 内这些最大值的均值。1500 步结束时仍活着的 episode 明确标作右删失；平均已观测长度不是完整生存期估计。摔倒率沿用主评测分母，即所有已观测 episode，包括右删失片段。", "",
        "实际终止代码：`unified_retrain_src/legged_gym/envs/base/legged_robot.py:118-124`。|roll| >0.8 rad，|pitch| >1.0 rad；指定 base body 的接触力范数 >1.0；episode_length_buf >1502 为超时，超时不计摔倒。实际 body 名称/索引见每个任务的 `termination_definition.json`。接触对方刚体字段未找到：原判定只读取 base 合接触力，因此报告称 base 接触阈值触发，不进一步断言接触对象。", "",
        "互斥归因为 timeout > base contact > roll > pitch > other；同时保留所有重叠 flags 和 roll-only。重叠百分比不必加和为 100%，不能把触发标志等同于唯一因果机制。", "",
        "恢复成功要求连续 50 个 policy steps 同时满足跟踪误差 <0.25 m/s、|roll 代理| <0.25、|pitch 代理| <0.25。时间从推扰后的第一测量步开始，含 50 步确认时间，dt=0.02 s。每次机会窗口 100 步；摔倒或完整窗口未恢复为失败，超时、观测终点及新推扰截断为删失。成功率=success/(success+failure)，删失另报；平均恢复时间仅含成功事件，零成功记未定义，不能填 0。", "",
        "新的恢复记录是 `sustained_recovery_events.csv.gz`；`recovery_events.csv` 和 `legacy_recovery_summary.json` 仅保留原瞬时恢复定义以便审计，未用于本补充统计。旧 x1.0 恢复率与新定义不可直接比较。", "",
        "对比为 Proposed 减对照，均值差的 95% CI 使用 Welch t。双侧标签置换穷举 C(16,8)=12870，包含 ties，无 Monte Carlo 和伪计数。Hedges g 用合并样本 SD 与 df=14 的精确 Gamma 小样本修正；合并方差为 0 时效应量未定义。", "",
        "Holm 主要终点族固定 42 项 (2 指标 × 3 档推扰 × 7 对照)；全局族固定 672 项 (15 共有指标 × 6 条件 × 7 + 2 推扰专属指标 × 3 × 7)，包含主要族。不可检验的预登记假设以内部 p=1 保留族大小，表中仍记不可检验，不将该占位值伪装为实测 p。", "",
        "精确双侧 p 的理论下限是 2/12870≈0.0001554；672 项全局 Holm 的可达最小调整 p 为 672×2/12870≈0.10443。因此本设计下全局校正不可能达到 0.05，属于预登记分析的功效限制；不能把全局不显著解释为方法等效。主要族 42 项不受这一绝对下限阻止。", "",
        "## 4. 完整描述统计","",
        "每个单元格为均值 ± SD [95% CI]；默认 8/8 个训练 seed。全部六条件和全部预登记指标均列出。推扰专属指标在非推扰条件记不适用。"])
    for condition in protocol["conditions"]:
        lines.extend(["","### "+CONDITIONS[condition]])
        table(lines,["指标"]+[METHODS[m] for m in protocol["methods"]],[(LABELS[metric],*[descriptive(lookup[(m,condition,metric)]) for m in protocol["methods"]]) for metric in LABELS])
    lines.extend(["原始每 seed 数字：`seed_metrics.csv`；长格式完整描述表：`descriptive_statistics.csv`。", "",
        "## 5. 主要终点比较","",
        "以下结论列按 42 项主要族 Holm 判断；全局 672 项校正另列。摔倒数越低越好，恢复成功率越高越好。未校正 Welch CI 不能代替经过 Holm 校正的结论。"])
    comparison_table(lines,primary,primary=True)
    primary_counts=collections.Counter(verdict(r,"primary") for r in primary)
    lines.append("主要族结论计数："+"；".join("%s %d 项"%item for item in sorted(primary_counts.items()))+"。完整表：`primary_comparisons.csv`。")
    append_remaining(lines,protocol,lookup,primary,secondary,reasons,legacy,intensity,seed_rows,manifest,formal_events,exits,primary_counts)


def append_remaining(lines,protocol,lookup,primary,secondary,reasons,legacy,intensity,seed_rows,manifest,formal_events,exits,primary_counts):
    from analyze import describe
    methods=protocol["methods"];pushes=protocol["conditions"][3:]
    lines.extend(["","## 6. 推扰强度与摔倒数","",
        "x1.0 直接引用 64 份既有主评测 `eval/push_disturbance/scenario_result.json`，没有正式重跑；x1.5、x2.0、x2.5 使用本补充结果。每条曲线均画出 8 个 seed 的点、均值与 t 95% CI。此处只作描述，不增加未登记的强度趋势检验。","",
        "![推扰强度与摔倒数](figs/push_intensity_falls.png)"])
    intensity_table=[]
    for method in methods:
        cells=[METHODS[method]]
        for level in (1.,1.5,2.,2.5):
            values=[float(r["value"]) for r in intensity if r["method"]==method and float(r["multiplier"])==level]
            d=describe(values);assert d["n"]==8
            cells.append("%s ± %s [%s, %s]"%(number(d["mean"]),number(d["std"]),number(d["ci_low"]),number(d["ci_high"])))
        intensity_table.append(cells)
    table(lines,["方法","x1.0 (沿用主评测)","x1.5","x2.0","x2.5"],intensity_table)
    zero_groups=[]
    for condition in pushes:
        for method in methods:
            r=lookup[(method,condition,"falls_per_100_episodes")]
            if float(r["mean"])==0 and float(r["std"])==0:
                zero_groups.append(CONDITIONS[condition]+" / "+METHODS[method])
    lines.append("8 个 seed 均为零摔倒的组："+("；".join(zero_groups) if zero_groups else "无")+"。全部档位照原方案保留，没有改档或择优重跑。")
    lines.extend(["","## 7. 终止原因与 roll 问题","",
        "下表列出全部六条件的汇总摔倒数及互斥归因占比。汇总 episode 计数仅作诊断描述，推断统计仍以训练 seed 为单位。超时不属于摔倒。零摔倒时原因比例未定义，不能解释成某原因风险为零。"])
    rows=[];roll_answer=[];recovery_rows=[]
    for condition in protocol["conditions"]:
        for method in methods:
            group=[r for r in reasons if r["method"]==method and r["condition"]==condition]
            total=sum(int(r["fall_count"]) for r in group)
            fraction=lambda key:100*sum(int(r[key]) for r in group)/total if total else None
            rows.append([CONDITIONS[condition],METHODS[method],total,*[number(fraction("exclusive_"+cause+"_count")) for cause in ("roll","pitch","base_contact","other")],sum(int(r["exclusive_timeout_count"]) for r in group)])
            if condition in pushes:
                recovery_rows.append([CONDITIONS[condition],METHODS[method],*[sum(int(r["recovery_"+outcome+"_count"]) for r in group) for outcome in ("success","failure","censored")]])
            if method=="proposed_zero_sum":
                item=dict(condition=condition,falls=total,any_roll_percent=fraction("roll_exceeded_count"),roll_only_percent=fraction("roll_only_count"))
                for flag in ("roll_exceeded","roll_only"):
                    values=[float(r[flag+"_fraction"]) for r in group if r[flag+"_fraction"]!=""]
                    item[flag+"_seed_summary"]=describe(values)
                roll_answer.append(item)
    table(lines,["条件","方法","摔倒总数","Roll %","Pitch %","Base %","其他 %","超时数"],rows)
    lines.extend(["重叠触发标志另列如下。这里 any-roll 可与 base/pitch 同时出现；roll-only 要求没有其他姿态/接触触发标志。"])
    table(lines,["条件","方法","Any roll %","Any pitch %","Any base %","Roll only %","有摔倒 seed 数"],[[CONDITIONS[c],METHODS[m],*[number(100*sum(int(r[key]) for r in group)/total if total else None) for key in ("roll_exceeded_count","pitch_exceeded_count","base_contact_count","roll_only_count")],sum(int(r["fall_count"])>0 for r in group)] for c in pushes for m in methods for group in [[r for r in reasons if r["method"]==m and r["condition"]==c]] for total in [sum(int(r["fall_count"]) for r in group)]])
    for r in roll_answer:
        n=r["roll_exceeded_seed_summary"]["n"]
        any_roll=r["any_roll_percent"];only=r["roll_only_percent"]
        if not r["falls"]:
            text="没有观测到摔倒，无法判断主要终止原因。"
        else:
            text="%d 次摔倒中，%s%% 含 roll 超限，%s%% 为 roll-only；%s。"%(r["falls"],number(any_roll),number(only),
                "roll-only 超过一半，支持‘主要是 roll 超限’这一描述" if only>50 else "any-roll 超过一半，但 roll-only 未超过一半，存在共同触发条件" if any_roll>50 else "roll 超限没有占到多数，不支持‘主要是 roll 超限’这一描述")
        d=r["roll_exceeded_seed_summary"];o=r["roll_only_seed_summary"]
        lines.extend(["", "**Proposed / %s：** %s 有摔倒的训练 seed 为 %d/8；这些 seed 的 any-roll 比例均值为 %s，roll-only 比例均值为 %s。零摔倒 seed 的原因比例未定义，仍保留于其他指标。"%(CONDITIONS[r["condition"]],text,n,number(d["mean"]),number(o["mean"]))])
    lines.append("Proposed 各训练 seed 的归因比例（分母为该 seed 的摔倒数；全方法逐 seed 明细见 `termination_seed_counts.csv`）：")
    table(lines,["条件","Seed","摔倒数","Any roll %","Roll only %"],
        [[CONDITIONS[r["condition"]],r["seed"],r["fall_count"],
          *[number(100*float(r[k]) if r[k]!="" else None) for k in ("roll_exceeded_fraction","roll_only_fraction")]]
         for r in reasons if r["method"]=="proposed_zero_sum"])
    lines.extend(["","旧 x1.0 仅有重叠边际计数，互斥归因和 roll-only 字段未找到。查阅了各方法/seed 的 `eval/push_disturbance/termination_diagnostics.json` 及 `scenario_result.json`，没有从边际计数推造联合原因；本次复现的两个 x1.0 任务不进入下表。"])
    table(lines,["方法 (旧 x1.0)","摔倒数","Any roll 数","Any pitch 数","Any base 数","超时数"],[[METHODS[m],*[sum(event_count(r[k]) for r in legacy if r["method"]==m) for k in ("fall_count","roll_exceeded_count","pitch_exceeded_count","base_contact_count","timeout_count")]] for m in methods])
    lines.extend(["","### 恢复事件的完整结局","",
        "每个 run 有 14×512=7168 次推扰机会；每种方法每档有 57344 次。下表计数是审计信息，成功率统计仍是先每 seed 求率，再跨 8 个 seed 汇总。失败、删失均不计入成功恢复时间的均值。"])
    table(lines,["条件","方法","成功","失败","删失"],recovery_rows)
    lines.extend(["","## 8. 次要终点比较","",
        "完整列出 630 项预登记次要比较，包含 Nominal、Low friction 和 Command change 的 roll 指标。结论采用 672 项全局 Holm；没有另行缩小检验族。零方差 Hedges g 未定义，条件性恢复时间缺失导致不可检验时也明确保留。"])
    for condition in protocol["conditions"]:
        lines.extend(["","### "+CONDITIONS[condition]])
        comparison_table(lines,[r for r in secondary if r["condition"]==condition])
    missing=[r for r in seed_rows if r["status"]=="NOT_DEFINED"]
    lines.extend(["","### 未定义的 seed 数值","",
        "所有 8 个 seed 均保留。以下仅指特定条件性指标数学上未定义，不表示剔除了 run；无成功事件时无法计算成功恢复时间。"])
    if missing:
        table(lines,["方法","Seed","条件","指标","状态"],[(METHODS[r["method"]],r["seed"],CONDITIONS[r["condition"]],LABELS[r["metric"]],"未定义") for r in missing])
    else:
        lines.append("没有适用但未定义的 seed 指标。")
    lines.extend(["","## 9. 资源、异常与处理","",
        "只在授权 GPU 上运行，每张卡最多一个我们的评测任务；其他进程没有被终止或更改。实际每卡耗时会受共享 GPU 计算负载影响。"])
    table(lines,["GPU","完成任务数","耗时中位数 (s)","耗时范围 (s)","实测峰值 (MiB)"],[[g,len(group),number(statistics.median(r["seconds"] for r in group)),"%s - %s"%(number(min(r["seconds"] for r in group)),number(max(r["seconds"] for r in group))),max(r["peak_gpu_memory_mib"] for r in group)] for g in ("0","2","3","5","6") for group in [[e for e in exits if e["gpu"]==g]] if group])
    checks=[e for e in formal_events if e["kind"]=="GPU_CHECK"]
    gpu6=[e["states"]["6"]["free_mib"] for e in checks if "6" in e["states"]]
    measurement=read_json(HERE/"resource_measurement.json")
    lines.append("复现阶段实测峰值 %d MiB；原队列 GPU 6 启动门槛为实测峰值加 2048 MiB，且要求可用显存严格大于门槛。原队列抽查 GPU 6 剩余显存范围 %d-%d MiB，成功完成 %d 个任务，另有 1 个 OOM 失败。恢复阶段未使用 GPU 6，仅使用 GPU 0。"%(measurement["peak_mib"],min(gpu6),max(gpu6),sum(e["gpu"]=="6" for e in exits)))
    disk=read_json(HERE/"disk_update.json");complete=read_json(HERE/"completion.json")
    lines.append("初始保守估算 %.9f GB；首个 x2.5 后更新为 %.9f GB；正式结果实际 %.9f GB，队列结束时全部新增目录 %.9f GB，/data 剩余 %.9f GB。运行中持续执行 3 GB 输出与 5 GB 剩余空间门槛。"%(protocol["resources"]["disk_estimate_bytes"]/1e9,disk["estimated_bytes"]/1e9,manifest["result_bytes"]/1e9,complete["disk"]["total_new_bytes"]/1e9,complete["disk"]["free_bytes"]["/data"]/1e9))
    stops=[e for e in formal_events if e["kind"]=="STOP"]
    lines.append("历史及恢复调度合计 STOP 事件 %d 个；最终纳入的 384 份结果退出码均为 0，validation.json 均通过。独立从逐步、逐 episode 和恢复事件重算的校验见 `validation.csv`。原 PPO seed 6 / low_friction 的 OOM 与三个中断记录保留，不将历史失败表述为从未发生。"%len(stops))
    lines.extend(["", "### 全部偏差与恢复记录", "",
        "原登记方案没有事先写明基础设施失败后的重跑规则。恢复是用户在 OOM 后明确授权的一次性基础设施处理；GPU 6 从恢复队列移除，GPU 0 为唯一恢复设备，最大并发为 1。恢复前后核对原 280 个任务所有文件的 SHA256，4 个旧目录原样移动并校验，未按性能选择重跑。",
        "原中断报告备份：[report_interrupted_20261122_182614.md](report_interrupted_20261122_182614.md)。归档映射见 [resume_archives.json](resume_archives.json)，恢复计划见 [resume_plan.json](resume_plan.json)。以下逐字引用 [DEVIATIONS.md](DEVIATIONS.md)，包含此前暂停、资源估算及撤回的临时修改：", "",
        "```text", (HERE/"DEVIATIONS.md").read_text().rstrip(), "```", ""])
    lines.extend(["评测前的 CPU 单元检查覆盖欧拉角顺序、终止前采样、episode 重置及持续恢复状态机。复现前修正了新脚本元数据序列化问题；没有修改封存方案、原训练/评测源码或已生成结果。绘图复用原分析的 Pillow 依赖 overlay，缓存均位于本补充目录。", "",
        "## 10. 图与复现命令","",
        "所有图均同时保存 PNG 和 PDF。"])
    for name in manifest["figure_paths"]:
        lines.append("- [%s](%s)，[PDF](%s)"%(name,name,str(Path(name).with_suffix(".pdf"))))
    lines.extend(["","原始 shell 操作记录见 `commands.md`，恢复操作见 `resume_commands.md`；384 条正式参数见 `eval_commands.txt`，104 条恢复参数见 `resume_commands.txt`；实际调度记录见 `scheduler_formal_*.jsonl` 和 `scheduler_resume_*.jsonl`。", "",
        "以下为从仓库根目录执行的实际工作流；prepare/repro/formal/register 和报告生成均拒绝覆盖已有文件。需要完整重现时应使用独立的新工作目录，并保留当前归档；不要在已有输出上直接重复调度。", "",
        "```bash", "# Python: /data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python",
        "python -B runs/unified_retrain/_analysis/supplement/register_protocol.py",
        "python -B runs/unified_retrain/_analysis/supplement/test_metrics.py",
        "python -B runs/unified_retrain/_analysis/supplement/run_supplement.py prepare",
        "python -B runs/unified_retrain/_analysis/supplement/run_supplement.py repro",
        "python -B runs/unified_retrain/_analysis/supplement/run_supplement.py formal",
        "# 原队列 OOM 停止后，按用户授权先归档，再仅在 GPU 0 单任务恢复",
        "python -B runs/unified_retrain/_analysis/supplement/resume_supplement.py prepare",
        "python -B runs/unified_retrain/_analysis/supplement/resume_supplement.py run",
        "python -B runs/unified_retrain/_analysis/supplement/analyze.py",
        "python -B runs/unified_retrain/_analysis/supplement/build_report.py",
        "python -B runs/unified_retrain/_analysis/supplement/verify_final.py",
        "```", "",
        "对当前归档可只读重算校验：`python -B runs/unified_retrain/_analysis/supplement/analyze.py --validate-completed`。精确运行环境和全部实际命令以 `commands.md` 及调度日志为准。", "",
        "## 11. 局限性","",
        "本补充实验是在看过主评测结果后设计的；推扰档位在运行前固定，未根据结果调整。它应明确标作补充实验，不能追溯称为主评测之前的预注册。", "",
        "n=8 个训练 seed、单一评测 seed、30 s 观测及固定交替推扰方向限制外推性。推扰为根速度覆盖，不等于现实接触力脉冲。姿态代理不是欧拉角，真实角度也只在 policy step 频率采样，步间峰值可能未观测。", "",
        "平均 episode 长度包含右删失片段，不是无偏的完整生存时间；每 episode 姿态最大值受观测长度影响。成功恢复时间只针对成功事件，方法间成功率不同可导致条件性选择差异。零摔倒/零方差的点区间不证明总体风险为零。", "",
        "终止 flags 可以共同触发，互斥归因优先级是事先指定的汇总规则；roll-only 与 any-roll 比例回答的是观测触发构成，不构成独立因果验证。旧 x1.0 没有新的联合原因及持续恢复记录，不能补造这些数据。", "",
        "恢复任务改用 GPU 0，四项完全一致的复现检查来自原评测阶段，没有追加 GPU 0 的跨设备复现实验。共享 GPU 的启动前显存检查不能预留显存，也不能消除之后的资源竞争。基础设施重跑及设备变更没有预先登记，详见全部偏差记录。", "",
        "全局 672 项 Holm 与 12870 种精确置换组合存在上述可达 p 值限制，所有全局不显著必须按这一功效限制解释；主要族也必须完整报告不显著及不利结果。Welch CI 为未做多重调整的区间，不能据此覆盖 Holm 判断。", ""])
    findings=dict(primary_verdict_counts=dict(primary_counts),global_verdict_counts=dict(collections.Counter(verdict(r,"global") for r in primary+secondary)),
        proposed_roll_diagnostics=roll_answer,proposed_primary_descriptive=[lookup[("proposed_zero_sum",c,m)] for c in pushes for m in ("falls_per_100_episodes","recovery_success_rate")],
        undefined_seed_metrics=len(missing),zero_fall_groups=zero_groups,report_source_sha256=sha(Path(__file__)))
    write_json(HERE/"report_findings.json",findings)
    backup=HERE/"report_interrupted_20261122_182614.md"
    expected=read_json(HERE/"interruption_artifact_manifest.json")["file_sha256"]["report.md"]
    assert sha(backup)==expected and sha(HERE/"report.md")==expected
    with (HERE/"report.md").open("w") as stream:
        stream.write("\n".join(lines))
    print(json.dumps(dict(status="PASS",report=str(HERE/"report.md"),primary_verdict_counts=dict(primary_counts)),ensure_ascii=False))


if __name__=="__main__":
    main()

