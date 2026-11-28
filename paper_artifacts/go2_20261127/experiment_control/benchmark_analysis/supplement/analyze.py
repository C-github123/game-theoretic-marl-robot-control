"""Recompute registered supplement endpoints, then infer at training-seed level."""
import argparse
import collections
import math
import os
from pathlib import Path
import statistics
import sys

from common import HERE, ANALYSIS, RUNS, read_csv, read_json, write_csv, write_json, verify_protocol, verify_evaluation_source, sha

sys.path.insert(0,str(ANALYSIS/"dependency_overlay"))
sys.path.insert(0,str(ANALYSIS))
os.environ["MPLCONFIGDIR"]=str(HERE/"_cache/matplotlib_analysis")
import numpy as np
from scipy import stats
import seed_statistics as inference

CAUSES=("roll","pitch","base_contact","other","timeout")
HIGHER={"recovery_success_rate","mean_observed_episode_seconds"}
SHORT=("Proposed","Cooperative","Same sign","Reversed","One sided","Asymmetric","MASQ","PPO")
COLORS=("#2878b5","#3b9b66","#b55d4b","#9467bd","#b79524","#388c91","#69717b","#bf5b8c")


def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10),(a,b)


def describe(values):
    if not values:
        return dict(n=0,mean=None,std=None,ci_low=None,ci_high=None)
    assert np.isfinite(values).all()
    n=len(values);mean=float(np.mean(values))
    sd=float(np.std(values,ddof=1)) if n>1 else None
    half=float(stats.t.ppf(.975,n-1)*sd/math.sqrt(n)) if n>1 else None
    return dict(n=n,mean=mean,std=sd,ci_low=mean-half if half is not None else None,ci_high=mean+half if half is not None else None)


def validate_job(job,protocol):
    path=Path(job["output"])
    r=read_json(path/"scenario_result.json")
    v=read_json(path/"validation.json")
    marker=read_json(RUNS/job["method"]/("seed_%d"%job["seed"])/"RUN_COMPLETE.json")
    assert v["status"]=="PASS" and all(v[k] for k in ("checkpoint_unchanged","model_unchanged","normalizers_restored_exactly","normalizers_unchanged"))
    assert r["group"]==job["method"] and r["training_seed"]==job["seed"] and r["scenario"]==job["condition"]
    assert r["num_envs"]==512 and r["eval_steps"]==1500 and r["evaluation_seed"]==1 and r["checkpoint_iteration"]==3000
    assert r["checkpoint_sha256"]==marker["checkpoint_sha256"] and r["training_code_hash"]==marker["code_hash"]
    assert r["supplement_phase"]=="formal" and r["supplement_protocol_sha256"]==sha(HERE/"protocol.json")
    assert r["supplement_source_sha256"]==sha(HERE/"evaluation_source_freeze.json")
    assert read_json(path/"supplement_source_manifest.json")==read_json(HERE/"evaluation_source_freeze.json")
    assert read_json(path/"source_manifest.json")==read_json(HERE/"evaluation_source_freeze.json")["primary_source"]
    config=read_json(path/"resolved_env.json")
    assert config["seed"]==1 and config["env"]["num_envs"]==512
    assert not config["domain_rand"]["randomize_friction"] and not config["domain_rand"]["push_robots"] and not config["noise"]["add_noise"]
    norms=read_json(path/"normalizer_restore.json")
    assert not norms["environment_training"] and norms["restored"]==norms["after_evaluation"]
    if job["method"]=="masq_baseline":
        assert norms["restored"]=={}
    if job["method"]=="single_agent_ppo":
        assert all(x["mean"]==0 and x["var"]==1 and not x["initialized"] for x in norms["restored"].values())
    if job["condition"]=="low_friction":
        physics=read_json(path/"physics.json")
        assert all(math.isclose(x,.30,abs_tol=1e-6) for x in [*physics["ground"].values(),physics["robot_friction_min"],physics["robot_friction_max"],*[f["friction"] for f in physics["foot_shapes"]]])
    if job["condition"]=="command_change":
        assert r["command_protocol"]=="v3" and r["scheduled_global_switch_count"]==29 and r["scheduled_env_switch_event_count"]==14848
    else:
        assert r["command_protocol"]=="v2"
    definition=read_json(path/"termination_definition.json")
    assert definition["contact_body_names"]==["base"] and definition["roll_threshold_rad"]==.8 and definition["pitch_threshold_rad"]==1.
    steps=read_csv(path/"per_step_metrics.csv")
    posture=read_csv(path/"posture_steps.csv.gz")
    episodes=read_csv(path/"episode_posture.csv.gz")
    old_episodes=read_csv(path/"per_episode_results.csv")
    recovery=read_csv(path/"sustained_recovery_events.csv.gz")
    assert len(steps)==len(posture)==1500 and [int(x["step"]) for x in posture]==list(range(1,1501))
    assert len(episodes)==len(old_episodes)==r["episode_count"]
    key=lambda row:(int(row["environment_id"]),row["episode_id"])
    assert {key(x):(int(x["episode_length_steps"]),x["outcome"]) for x in episodes}=={key(x):(int(x["episode_length_steps"]),x["outcome"]) for x in old_episodes}
    assert sum(int(x["episode_length_steps"]) for x in episodes)==512*1500
    falls=[x for x in episodes if x["outcome"]=="fall"]
    assert len(falls)==r["fall_event_count"]==sum(int(x["falls"]) for x in steps)
    values={metric:statistics.mean(float(x[metric]) for x in steps) for metric in ("velocity_tracking_error","foot_slip")}
    values["pitch_proxy_rms"]=math.sqrt(statistics.mean(float(x["pitch_square"]) for x in steps))
    for metric,column in (("roll_proxy_rms","roll_proxy_square"),("roll_angle_rms_rad","roll_angle_square"),("pitch_angle_rms_rad","pitch_angle_square")):
        values[metric]=math.sqrt(statistics.mean(float(x[column]) for x in posture))
    values["falls_per_100_episodes"]=100*len(falls)/len(episodes)
    values["mean_observed_episode_seconds"]=statistics.mean(int(x["episode_length_steps"]) for x in episodes)*r["policy_dt_seconds"]
    values["episode_max_abs_roll_mean_rad"]=statistics.mean(float(x["max_abs_roll_rad"]) for x in episodes)
    values["episode_max_abs_pitch_mean_rad"]=statistics.mean(float(x["max_abs_pitch_rad"]) for x in episodes)
    for x in episodes:
        assert 0<=float(x["max_abs_roll_rad"])<=math.pi+1e-6 and 0<=float(x["max_abs_pitch_rad"])<=math.pi/2+1e-6
        if int(x["roll_exceeded"]):
            assert float(x["max_abs_roll_rad"])>.8
        if int(x["pitch_exceeded"]):
            assert float(x["max_abs_pitch_rad"])>1.
    reason=dict(method=job["method"],seed=job["seed"],condition=job["condition"],fall_count=len(falls),episode_count=len(episodes),source=str(path))
    for cause in CAUSES:
        count=sum(x["exclusive_cause"]==cause for x in episodes)
        assert count==r["termination_"+cause+"_count"]
        reason["exclusive_"+cause+"_count"]=count
        values["termination_"+cause+"_per_100_episodes"]=100*count/len(episodes)
    assert sum(reason["exclusive_"+c+"_count"] for c in CAUSES if c!="timeout")==len(falls)
    for flag in ("roll_exceeded","pitch_exceeded","base_contact","roll_only"):
        count=sum(int(x[flag]) for x in falls)
        assert count==r["fall_"+flag+"_count"]
        reason[flag+"_count"]=count
        reason[flag+"_fraction"]=count/len(falls) if falls else None
    push=job["condition"].startswith("push_")
    assert len(recovery)==(7168 if push else 0)==r["recovery_attempt_count"]
    counts={k:sum(x["outcome"]==k for x in recovery) for k in ("success","failure","censored")}
    assert sum(counts.values())==len(recovery)
    for k,count in counts.items():
        assert count==r["recovery_"+k+"_count"]
        reason["recovery_"+k+"_count"]=count
    times=[]
    for x in recovery:
        close(float(x["elapsed_seconds"]),int(x["elapsed_steps"])*r["policy_dt_seconds"])
        if x["outcome"]=="success":
            assert int(x["final_streak"])==50 and 50<=int(x["elapsed_steps"])<=100
            times.append(float(x["elapsed_seconds"]))
    resolved=counts["success"]+counts["failure"]
    values["recovery_success_rate"]=counts["success"]/resolved if resolved else None
    values["recovery_time_success_mean_seconds"]=statistics.mean(times) if times else None
    if push:
        samples=read_json(path/"push_samples.json")["samples"]
        assert [x["step"] for x in samples]==[100,200,700,1400]
        level=protocol["pushes"]["levels"][job["condition"]]
        for sample in samples:
            direction=-1. if (sample["step"]//100)%2 else 1.
            expected=(direction*level["vx"],-direction*level["vy"])
            assert all(math.isclose(a,b,abs_tol=1e-6) for row in sample["after_write"]+sample["after_simulator_refresh"] for a,b in zip(row,expected))
    for metric,value in values.items():
        if value is None:
            assert r[metric] is None
        else:
            close(value,r[metric])
    log=(path/"eval.log").read_text(errors="replace")
    assert not any(token in log.lower() for token in ("traceback (most recent call last)","out of memory","segmentation fault"))
    return values,reason,dict(method=job["method"],seed=job["seed"],condition=job["condition"],status="PASS",episodes=len(episodes),
                             falls=len(falls),recovery_events=len(recovery),scenario_sha256=sha(path/"scenario_result.json"),
                             result_bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()))


def make_plots(protocol,groups,summary,intensity,reasons,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir()
    names=[]
    def save(fig,name):
        for extension in ("png","pdf"):
            fig.savefig(out/(name+"."+extension),dpi=180)
        plt.close(fig);names.append("figs/"+name+".png")
    fig,ax=plt.subplots(figsize=(11.5,5.5),layout="constrained")
    x=np.array([1.,1.5,2.,2.5])
    for i,method in enumerate(protocol["methods"]):
        d=[]
        for j,level in enumerate(x):
            values=[r["value"] for r in intensity if r["method"]==method and r["multiplier"]==level]
            assert len(values)==8
            d.append(describe(values))
            jitter=(i-3.5)*.015+np.linspace(-.006,.006,8)
            ax.scatter(level+jitter,values,s=14,color=COLORS[i],alpha=.55)
        means=[r["mean"] for r in d]
        ax.errorbar(x,means,yerr=[[r["mean"]-r["ci_low"] for r in d],[r["ci_high"]-r["mean"] for r in d]],
                    color=COLORS[i],marker="o",markersize=4,capsize=3,linewidth=1.4,label=SHORT[i])
    ax.set_xticks(x,["1.0","1.5","2.0","2.5"]);ax.set_xlabel("Push multiplier")
    ax.set_ylabel("Falls / 100 observed episodes");ax.grid(axis="y",alpha=.2)
    ax.legend(loc="upper left",bbox_to_anchor=(1.01,1),frameon=False)
    save(fig,"push_intensity_falls")
    for condition in protocol["conditions"][:3]:
        for metric,label in (("roll_proxy_rms","Roll proxy RMS (dimensionless)"),("roll_angle_rms_rad","Roll angle RMS (rad)"),("pitch_angle_rms_rad","Pitch angle RMS (rad)")):
            fig,ax=plt.subplots(figsize=(10.5,4.8),layout="constrained")
            for i,method in enumerate(protocol["methods"]):
                values=groups[(method,condition,metric)]
                d=describe(values)
                ax.scatter(i+np.linspace(-.17,.17,8),values,color=COLORS[i],s=25)
                ax.errorbar(i,d["mean"],yerr=[[d["mean"]-d["ci_low"]],[d["ci_high"]-d["mean"]]],fmt="D",color="black",capsize=4)
            ax.set_xticks(range(8),SHORT,rotation=25,ha="right");ax.set_title(condition.replace("_"," ").title())
            ax.set_ylabel(label);ax.grid(axis="y",alpha=.2)
            save(fig,condition+"_"+metric)
    for condition in protocol["conditions"][3:]:
        fig,ax=plt.subplots(figsize=(10.5,4.8),layout="constrained")
        bottom=np.zeros(8)
        for cause,color in zip(CAUSES[:4],("#7d68b5","#e29b40","#388c91","#8a8a8a")):
            percentages=[]
            for method in protocol["methods"]:
                rows=[r for r in reasons if r["method"]==method and r["condition"]==condition]
                total=sum(r["fall_count"] for r in rows)
                percentages.append(100*sum(r["exclusive_"+cause+"_count"] for r in rows)/total if total else 0)
            ax.bar(range(8),percentages,bottom=bottom,label=cause,color=color,width=.65)
            bottom+=percentages
        ax.set_xticks(range(8),SHORT,rotation=25,ha="right");ax.set_ylim(0,105)
        for i,method in enumerate(protocol["methods"]):
            if not sum(r["fall_count"] for r in reasons if r["method"]==method and r["condition"]==condition):
                ax.text(i,3,"No falls",rotation=90,ha="center",va="bottom",fontsize=8)
        ax.set_ylabel("Share of observed falls (%)");ax.set_title(condition+"; exclusive priority: base > roll > pitch")
        ax.legend(ncol=4,frameon=False,loc="upper left",bbox_to_anchor=(0,1.23))
        save(fig,condition+"_termination_causes")
    return names


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-completed",action="store_true")
    args=parser.parse_args()
    protocol=verify_protocol();verify_evaluation_source()
    plan=read_json(HERE/"plan.json")
    if not args.validate_completed:
        assert read_json(HERE/"completion.json")["status"]=="PASS"
        assert not (HERE/"seed_metrics.csv").exists() and not (HERE/"figs").exists()
    metrics=protocol["endpoints"]["shared_metrics"]+protocol["endpoints"]["push_only_metrics"]
    seed_rows=[];reason_rows=[];validations=[];groups=collections.defaultdict(list)
    for job in plan["formal"]:
        if args.validate_completed and not (Path(job["output"])/"validation.json").exists():
            continue
        values,reason,validation=validate_job(job,protocol)
        reason_rows.append(reason);validations.append(validation)
        for metric in metrics:
            value=values[metric]
            applicable=metric not in protocol["endpoints"]["push_only_metrics"] or job["condition"].startswith("push_")
            status="OK" if value is not None else "NOT_DEFINED" if applicable else "NOT_APPLICABLE"
            seed_rows.append(dict(method=job["method"],seed=job["seed"],condition=job["condition"],metric=metric,
                                  value=value,status=status,source=str(Path(job["output"])/"scenario_result.json")))
            if value is not None:
                groups[(job["method"],job["condition"],metric)].append(value)
    if args.validate_completed:
        print("PASS: %d completed formal tasks recomputed; no interim hypothesis testing"%len(validations))
        return
    assert len(validations)==384 and len(seed_rows)==6528
    summary=[]
    for method in protocol["methods"]:
        for condition in protocol["conditions"]:
            for metric in metrics:
                applicable=metric not in protocol["endpoints"]["push_only_metrics"] or condition.startswith("push_")
                values=groups[(method,condition,metric)]
                summary.append(dict(method=method,condition=condition,metric=metric,n_total=8,
                    status="NOT_APPLICABLE" if not applicable else "OK" if len(values)==8 else "PARTIAL_OR_UNDEFINED",**describe(values)))
    comparisons=[]
    for condition in protocol["conditions"]:
        for metric in metrics:
            applicable=metric not in protocol["endpoints"]["push_only_metrics"] or condition.startswith("push_")
            primary=condition.startswith("push_") and metric in ("falls_per_100_episodes","recovery_success_rate")
            for other in protocol["methods"][1:]:
                a,b=groups[("proposed_zero_sum",condition,metric)],groups[(other,condition,metric)]
                row=dict(condition=condition,metric=metric,reference="proposed_zero_sum",other_method=other,
                    registered_hypothesis=applicable,primary=primary,n_proposed=len(a),n_other=len(b),
                    status="NOT_APPLICABLE" if not applicable else "OK" if len(a)==len(b)==8 else "NOT_TESTABLE")
                if row["status"]=="OK":
                    row.update(inference.compare(a,b))
                comparisons.append(row)
    for flag,label,expected in (("registered_hypothesis","global",672),("primary","primary",42)):
        family=[r for r in comparisons if r[flag]]
        assert len(family)==expected
        adjusted=inference.holm([r["permutation_p"] if r["status"]=="OK" else 1. for r in family])
        for row,p in zip(family,adjusted):
            row["holm_"+label+"_m"]=expected
            row["holm_"+label+"_p"]=p if row["status"]=="OK" else None
    intensity=[];legacy_reasons=[]
    for method in protocol["methods"]:
        for seed in range(1,9):
            path=RUNS/method/("seed_%d"%seed)/"eval/push_disturbance"
            old=read_json(path/"scenario_result.json")
            intensity.append(dict(method=method,seed=seed,multiplier=1.,value=old["falls_per_100_episodes"],source=str(path/"scenario_result.json"),dataset="primary_reused"))
            diag=read_json(path/"termination_diagnostics.json")
            legacy_reasons.append(dict(method=method,seed=seed,condition="push_x1.0",fall_count=old["fall_event_count"],
                roll_exceeded_count=diag["negative_roll_count"]+diag["positive_roll_count"],pitch_exceeded_count=diag["pitch_count"],
                base_contact_count=diag["contact_count"],other_count=diag["other_count"],timeout_count=diag["timeout_count"],
                exclusive_causes="NOT_FOUND",roll_only="NOT_FOUND",source=str(path/"termination_diagnostics.json")))
    for row in seed_rows:
        if row["metric"]=="falls_per_100_episodes" and row["condition"].startswith("push_"):
            intensity.append(dict(method=row["method"],seed=row["seed"],multiplier=float(row["condition"].split("x")[1]),
                value=row["value"],source=row["source"],dataset="supplement"))
    figures=make_plots(protocol,groups,summary,intensity,reason_rows,HERE/"figs")
    for name,rows in (("seed_metrics.csv",seed_rows),("descriptive_statistics.csv",summary),("comparisons.csv",comparisons),
        ("primary_comparisons.csv",[r for r in comparisons if r["primary"]]),
        ("secondary_comparisons.csv",[r for r in comparisons if r["registered_hypothesis"] and not r["primary"]]),
        ("termination_seed_counts.csv",reason_rows),("legacy_x1_termination_counts.csv",legacy_reasons),
        ("push_intensity_seed_values.csv",intensity),("validation.csv",validations)):
        write_csv(HERE/name,rows)
    write_json(HERE/"statistics_manifest.json",dict(status="PASS",protocol_sha256=sha(HERE/"protocol.json"),
        formal_tasks=384,seed_metric_rows=len(seed_rows),descriptive_rows=len(summary),
        primary_planned=42,global_planned=672,primary_testable=sum(r["primary"] and r["status"]=="OK" for r in comparisons),
        global_testable=sum(r["registered_hypothesis"] and r["status"]=="OK" for r in comparisons),
        min_two_sided_permutation_p=2/12870,min_possible_global_holm_p=672*2/12870,
        figure_paths=figures,result_bytes=sum(r["result_bytes"] for r in validations),
        analysis_source_sha256=sha(Path(__file__)),all_training_seeds_retained=True))
    print("PASS: 384 tasks, 6528 seed metrics, 42 primary and 672 global registered hypotheses, %d figures"%len(figures))


if __name__=="__main__":
    main()
