"""Validate all 256 evaluations, then aggregate and infer using training seeds only."""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE/"dependency_overlay"))
os.environ.setdefault("MPLCONFIGDIR",str(HERE/"mpl_cache"))
import numpy as np
from scipy.stats import rankdata
import seed_statistics as inference

METHODS=("proposed_zero_sum","cooperative","same_sign","reversed","one_sided","asymmetric","masq_baseline","single_agent_ppo")
CONDITIONS=("nominal","low_friction","push_disturbance","command_change")
METRICS=("velocity_tracking_error","pitch_rms","roll_rms","foot_slip","falls_per_100_episodes","recovery_success_rate","mean_survival_seconds")
LABELS={"velocity_tracking_error":"Tracking error (m/s)","pitch_rms":"Projected-gravity-x RMS (dimensionless)",
        "roll_rms":"Roll RMS: not found","foot_slip":"Foot slip (m/s)",
        "falls_per_100_episodes":"Falls / 100 observed episodes","recovery_success_rate":"Push recovery success (fraction)",
        "mean_survival_seconds":"Mean observed episode duration (s)"}
HIGHER={"recovery_success_rate","mean_survival_seconds"}


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path,rows):
    with path.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)


def write_json(path,data):
    with path.open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False);stream.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_all(allow_incomplete=False):
    rows,validation,q_rows=[],[],[]
    common_manifest=None
    for method in METHODS:
        for seed in range(1,9):
            run=HERE.parent/method/("seed_%d"%seed)
            marker=json.loads((run/"RUN_COMPLETE.json").read_text())
            for condition in CONDITIONS:
                path=run/"eval"/condition
                if allow_incomplete and not (path/"validation.json").exists():
                    continue
                result=json.loads((path/"scenario_result.json").read_text())
                passed=json.loads((path/"validation.json").read_text())
                norms=json.loads((path/"normalizer_restore.json").read_text())
                physics=json.loads((path/"physics.json").read_text())
                config=json.loads((path/"resolved_env.json").read_text())
                manifest=json.loads((path/"source_manifest.json").read_text())
                events=json.loads((path/"events.json").read_text())
                if common_manifest is None:
                    common_manifest=manifest
                assert manifest==common_manifest
                assert result["evaluation_code_hash"]==manifest["code_hash"]
                assert result["training_code_hash"]==marker["code_hash"]
                assert norms["checkpoint_sha256"]==marker["checkpoint_sha256"]
                assert config["seed"]==1 and config["env"]["num_envs"]==512
                assert math.isclose(config["env"]["episode_length_s"],30.02,abs_tol=1e-9)
                assert passed["status"]=="PASS" and all(passed[k] for k in ("checkpoint_unchanged","model_unchanged","normalizers_restored_exactly","normalizers_unchanged"))
                assert result["checkpoint_iteration"]==3000 and result["checkpoint_sha256"]==marker["checkpoint_sha256"]
                assert result["training_seed"]==seed and result["group"]==method and result["scenario"]==condition
                assert result["evaluation_seed"]==1 and result["num_envs"]==512 and result["eval_steps"]==1500
                assert result["episode_cap_steps"]==1502 and result["formal_run"]
                assert result["normalizers_frozen"] and norms["unchanged_during_evaluation"] and not norms["environment_training"]
                assert norms["restored"]==norms["after_evaluation"]
                assert not config["domain_rand"]["randomize_friction"] and not config["domain_rand"]["push_robots"]
                assert not config["noise"]["add_noise"]
                if condition=="push_disturbance":
                    assert [e["step"] for e in events["pushes"]]==list(range(100,1500,100))
                    for index,event in enumerate(events["pushes"],1):
                        sign=(-1.)**index
                        assert math.isclose(event["velocity_xy"][0],sign*1.2,abs_tol=1e-6)
                        assert math.isclose(event["velocity_xy"][1],-sign*.6,abs_tol=1e-6)
                else:
                    assert events["pushes"]==[]
                if condition=="low_friction":
                    assert physics["foot_shapes"] and physics["ground"]
                    values=[*physics["ground"].values(),physics["robot_friction_min"],physics["robot_friction_max"]]
                    values.extend(r["friction"] for r in physics["foot_shapes"])
                    assert all(math.isclose(v,.3,abs_tol=1e-6) for v in values)
                if condition=="command_change":
                    assert result["command_protocol"]=="v3" and result["protocol_version"].startswith("command-change-v3.0.0")
                    assert result["scheduled_global_switch_count"]==29 and result["scheduled_env_switch_event_count"]==14848
                    sequence=json.loads((path/"command_sequence_manifest.json").read_text())
                    expected_sequence=json.loads((ROOT/"unified_retrain_src/configs/command_sequences/evaluation_seed_1_manifest.json").read_text())
                    assert sequence==expected_sequence
                else:
                    assert result["command_protocol"]=="v2" and result["protocol_version"].startswith("reward-allocation-evaluation-v2.0.0")
                log=(path/"eval.log").read_text(errors="replace")
                assert not re.search(r"Traceback \(most recent call last\)|out of memory|Segmentation fault|(?:RuntimeError|AssertionError):",log,re.I)
                assert not re.search(r"\bnan\b|\binfinity\b",log,re.I)
                steps=read_csv(path/"per_step_metrics.csv")
                episodes=read_csv(path/"per_episode_results.csv")
                recovery=read_csv(path/"recovery_events.csv")
                assert len(steps)==1500 and [int(r["step"]) for r in steps]==list(range(1,1501))
                assert len(episodes)==result["episode_count"]
                assert sum(int(r["episode_length_steps"]) for r in episodes)==512*1500
                assert all(int(r["episode_length_steps"])>0 for r in episodes)
                falls=sum(r["outcome"]=="fall" for r in episodes)
                assert falls==result["fall_event_count"]==sum(int(r["falls"]) for r in steps)
                values={k:float(np.mean([float(r[k]) for r in steps])) for k in ("velocity_tracking_error","foot_slip")}
                values["pitch_rms"]=math.sqrt(float(np.mean([float(r["pitch_square"]) for r in steps])))
                values["falls_per_100_episodes"]=100*falls/len(episodes)
                values["mean_survival_seconds"]=float(np.mean([int(r["episode_length_steps"]) for r in episodes]))*result["policy_dt_seconds"]
                values["roll_rms"]=None
                values["recovery_success_rate"]=None
                if condition=="push_disturbance":
                    assert len(recovery)==result["recovery_attempt_count"]==7168
                    success=sum(r["outcome"]=="success" for r in recovery)
                    failure=sum(r["outcome"]=="failure" for r in recovery)
                    censored=sum(r["outcome"]=="censored" for r in recovery)
                    assert success+failure+censored==len(recovery)
                    assert success==result["recovery_success_count"] and failure==result["recovery_failure_count"]
                    values["recovery_success_rate"]=success/(success+failure) if success+failure else None
                for metric,value in values.items():
                    if value is not None:
                        expected=result["mean_episode_length"]*result["policy_dt_seconds"] if metric=="mean_survival_seconds" else result[metric]
                        assert math.isclose(value,expected,rel_tol=1e-9,abs_tol=1e-10),(path,metric,value,expected)
                    status="OK" if value is not None else "NOT_FOUND"
                    if metric=="recovery_success_rate" and condition!="push_disturbance":
                        status="NOT_APPLICABLE"
                    rows.append(dict(method=method,seed=seed,condition=condition,metric=metric,value=value,status=status,
                                     source=str(path/"scenario_result.json"),definition=LABELS[metric]))
                q_enabled=method not in ("masq_baseline","single_agent_ppo")
                assert result["q_computed"]==q_enabled
                if q_enabled:
                    expected_pairs={"proposed_zero_sum":(1.,-1.),"cooperative":(0.,0.),"same_sign":(1.,1.),
                                    "reversed":(-1.,1.),"one_sided":(2.,0.),"asymmetric":(4./3.,-2./3.)}
                    assert (result["q_stance_coef"],result["q_swing_coef"])==expected_pairs[method]
                if not q_enabled:
                    assert result["normalization_source"]=="not used by reward"
                    if method=="masq_baseline":
                        assert norms["restored"]=={}
                    else:
                        assert all(v["mean"]==0 and v["var"]==1 and not v["initialized"] for v in norms["restored"].values())
                q_rows.append(dict(method=method,seed=seed,condition=condition,q_diagnostics_status="APPLICABLE" if q_enabled else "NOT_APPLICABLE",
                                   q_computed=q_enabled,normalizer_source=result["normalization_source"]))
                validation.append(dict(method=method,seed=seed,condition=condition,status="PASS",episodes=len(episodes),falls=falls,
                     recovery_events=len(recovery),scenario_sha256=digest(path/"scenario_result.json"),
                     evaluation_code_hash=manifest["code_hash"],meshgrid_warning="UserWarning: torch.meshgrid" in log,
                     result_bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file())))
    return rows,validation,q_rows


def old_comparisons(summary):
    old=read_csv(HERE/"old_summary.csv")+read_csv(HERE/"old_additional_summary.csv")
    old_by={(r["dataset"],r["method"],r["condition"],r["metric"]):r for r in old}
    comparisons=[]
    ranks=[]
    new_by={(r["method"],r["condition"],r["metric"]):r for r in summary}
    for dataset in ("old_main","old_ablation","old_additional"):
        for current in summary:
            key=(dataset,current["method"],current["condition"],current["metric"])
            previous=old_by.get(key,{})
            entry=dict(dataset=dataset,method=current["method"],condition=current["condition"],metric=current["metric"],
                       old_n=previous.get("n",0),old_mean=previous.get("mean"),old_std=previous.get("std"),
                       new_n=current["n"],new_mean=current.get("mean"),new_std=current.get("std"),
                       old_status=previous.get("status","NOT_FOUND"),new_status=current["status"])
            if previous.get("mean") not in (None,"") and current.get("mean") is not None:
                entry["new_minus_old"]=current["mean"]-float(previous["mean"])
            comparisons.append(entry)
        for condition in CONDITIONS:
            for metric in METRICS:
                available=[m for m in METHODS if old_by.get((dataset,m,condition,metric),{}).get("status")=="OK" and new_by[(m,condition,metric)]["status"]=="OK"]
                if len(available)<2:
                    continue
                direction=-1 if metric in HIGHER else 1
                ov=[float(old_by[(dataset,m,condition,metric)]["mean"])*direction for m in available]
                nv=[new_by[(m,condition,metric)]["mean"]*direction for m in available]
                before,after=rankdata(ov,method="min"),rankdata(nv,method="min")
                for m,a,b in zip(available,before,after):
                    ranks.append(dict(dataset=dataset,condition=condition,metric=metric,method=m,
                                      old_rank=int(a),new_rank=int(b),changed=a!=b,common_method_count=len(available)))
    return comparisons,ranks


def plots(summary,groups,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels=("Proposed","Cooperative","Same sign","Reversed","One sided","Asymmetric","MASQ","PPO")
    colors=("#2878b5","#3b9b66","#b55d4b","#9467bd","#b79524","#388c91","#69717b","#bf5b8c")
    figures=[]
    for condition in CONDITIONS:
        for metric in METRICS:
            keys=[(m,condition,metric) for m in METHODS]
            if not all(len(groups[k])==8 for k in keys):
                continue
            fig,ax=plt.subplots(figsize=(10.5,4.8),layout="constrained")
            for index,key in enumerate(keys):
                values=np.array(groups[key])
                d=inference.describe(values)
                ax.scatter(index+np.linspace(-.17,.17,8),values,s=27,c=colors[index],alpha=.85,zorder=3)
                ax.errorbar(index,d["mean"],yerr=[[d["mean"]-d["ci_low"]],[d["ci_high"]-d["mean"]]],
                            fmt="D",color="black",markersize=4,capsize=5,linewidth=1.5,zorder=4)
            ax.set_xticks(range(8),labels,rotation=25,ha="right")
            ax.set_ylabel(LABELS[metric]);ax.set_title(condition.replace("_"," ").title())
            ax.grid(axis="y",alpha=.2);ax.spines[["top","right"]].set_visible(False)
            path=out/(condition+"_"+metric)
            fig.savefig(str(path)+".png",dpi=180);fig.savefig(str(path)+".pdf");plt.close(fig)
            figures.append(str(path.relative_to(out.parent))+".png")
    return figures


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only",action="store_true")
    parser.add_argument("--validate-completed",action="store_true",help="Validate completed results without statistical output")
    parser.add_argument("--output",type=Path,default=HERE,help="New directory for recomputation; existing results are never overwritten")
    args=parser.parse_args()
    out=args.output.resolve()
    rows,validation,q=extract_all(allow_incomplete=args.validate_completed)
    if args.validate_completed:
        print("PASS: %d completed evaluations; no partial statistical inference"%len(validation))
        return
    assert len(validation)==256
    if args.validate_only:
        print("PASS: 256 evaluations; metrics recomputed from step/episode/recovery records")
        return
    expected=("seed_metrics.csv","descriptive_statistics.csv","proposed_comparisons.csv","low_friction_paired.csv", "old_new_comparison.csv","rank_changes.csv","evaluation_validation.csv","q_diagnostics_status.csv","statistics_manifest.json")
    if any((out/name).exists() for name in expected) or (out/"figs").exists():
        raise SystemExit("Refusing to overwrite statistical outputs")
    out.mkdir(parents=True,exist_ok=True)
    groups=collections.defaultdict(list)
    status={}
    for r in rows:
        key=(r["method"],r["condition"],r["metric"])
        status[key]=r["status"]
        if r["value"] is not None:
            groups[key].append(r["value"])
    summary=[]
    for method in METHODS:
        for condition in CONDITIONS:
            for metric in METRICS:
                key=(method,condition,metric)
                d=inference.describe(groups[key]) if len(groups[key])==8 else dict(n=len(groups[key]),mean=None,std=None,ci_low=None,ci_high=None)
                summary.append(dict(method=method,condition=condition,metric=metric,status=status[key],**d))
    contrasts=[]
    for condition in CONDITIONS:
        for metric in METRICS:
            a=groups[(METHODS[0],condition,metric)]
            for method in METHODS[1:]:
                b=groups[(method,condition,metric)]
                entry=dict(reference=METHODS[0],other_method=method,condition=condition,metric=metric,n_proposed=len(a),n_other=len(b))
                if len(a)==len(b)==8:
                    entry.update(status="OK",**inference.compare(a,b))
                else:
                    entry["status"]=status[(method,condition,metric)]
                contrasts.append(entry)
    eligible=[r for r in contrasts if r["status"]=="OK"]
    for r,p in zip(eligible,inference.holm([r["permutation_p"] for r in eligible])):
        r.update(holm_global_p=p,holm_global_m=len(eligible))
    for metric in METRICS:
        family=[r for r in eligible if r["metric"]==metric]
        for r,p in zip(family,inference.holm([r["permutation_p"] for r in family])):
            r.update(holm_within_metric_p=p,holm_within_metric_m=len(family))
            r["significant_global"]=r["holm_global_p"]<.05
            better=(r["difference"]>0) if metric in HIGHER else (r["difference"]<0)
            r["proposed_direction"]="better" if better else "equal" if r["difference"]==0 else "worse"
    paired=[]
    for method in METHODS:
        for metric in ("foot_slip","velocity_tracking_error"):
            paired.append(dict(method=method,metric=metric,**inference.paired(groups[(method,"low_friction",metric)],groups[(method,"nominal",metric)])))
    for r,p in zip(paired,inference.holm([r["paired_permutation_p"] for r in paired])):
        r["holm_16_p"]=p
    comparisons,ranks=old_comparisons(summary)
    figures=out/"figs";figures.mkdir()
    paths=plots(summary,groups,figures)
    for name,values in (("seed_metrics.csv",rows),("descriptive_statistics.csv",summary),("proposed_comparisons.csv",contrasts),
                        ("low_friction_paired.csv",paired),("old_new_comparison.csv",comparisons),("rank_changes.csv",ranks),
                        ("evaluation_validation.csv",validation),("q_diagnostics_status.csv",q)):
        write_csv(out/name,values)
    write_json(out/"statistics_manifest.json",dict(training_seed_unit=True,n=8,completed_evaluations=256,
        exact_label_permutations=12870,paired_sign_permutations=256,global_holm_tests=len(eligible),
        within_metric_holm_tests={metric:sum(r["metric"]==metric for r in eligible) for metric in METRICS},
        descriptive_ci="Student t, df=7, no clipping to physical bounds",difference="Proposed minus comparator",
        difference_ci="Welch t, unadjusted 95%; multiplicity adjustments apply to exact permutation p-values",
        effect_size="Hedges g with exact gamma correction, pooled sample variance, df=14; undefined if pooled variance is zero",
        nearly_unchanged="Absolute relative mean change below 1%; descriptive flag, not an equivalence test",
        figure_paths=paths,result_bytes=sum(r["result_bytes"] for r in validation)))
    print(json.dumps(dict(evaluations=256,seed_metric_rows=len(rows),contrasts=len(contrasts),valid_contrasts=len(eligible),figures=len(paths))))


if __name__=="__main__":
    main()
