"""One-time preparation, strict reproduction gate, then bounded supplement queue."""
import argparse
import csv
import datetime
import difflib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from common import HERE, ANALYSIS, ROOT, RUNS, read_json, sha, verify_protocol, verify_evaluation_source, write_json

sys.path.insert(0,str(ROOT/"scripts"))
from unified_jobs import runtime_environment
from unified.provenance import source_manifest

GPUS=("2","3","5","6")


def environment(gpu):
    env=runtime_environment(gpu)
    cache=HERE/"_cache"/("gpu_"+gpu)
    (cache/"tmp").mkdir(parents=True,exist_ok=True)
    env.update(PYTHONPATH=str(ANALYSIS/"dependency_overlay")+":"+env["PYTHONPATH"],
        TORCH_EXTENSIONS_DIR=str(cache/"torch_extensions"),CUDA_CACHE_PATH=str(cache/"cuda"),
        XDG_CACHE_HOME=str(cache),MPLCONFIGDIR=str(cache/"matplotlib"),TMPDIR=str(cache/"tmp"))
    return env


def gpu_state():
    result=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    states={}
    for fields in csv.reader(result.splitlines()):
        index,uuid,used,free,util=[v.strip() for v in fields]
        if index in GPUS:
            states[index]=dict(uuid=uuid,used_mib=int(used),free_mib=int(free),utilization=int(util))
    text=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],text=True)
    memory={}
    for fields in csv.reader(text.splitlines()):
        if len(fields)==3:
            try:
                memory[int(fields[1])]=int(fields[2])
            except ValueError:
                pass
    return states,memory,text


def bytes_in(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def space_check(plan):
    total=bytes_in(HERE)+sum(bytes_in(Path(j["output"])) for j in plan["formal"])
    free={path:shutil.disk_usage(path).free for path in ("/data","/data1")}
    if total>=3000000000 or free["/data"]<5000000000 or free["/data1"]<5000000000:
        raise RuntimeError("Disk gate failed: "+str(dict(total_bytes=total,free=free)))
    return dict(total_new_bytes=total,free_bytes=free)


def prepare(protocol):
    assert not (HERE/"plan.json").exists(),"Preparation already exists"
    formal=[]
    code=source_manifest()
    def job(method,seed,condition,phase):
        run=RUNS/method/("seed_%d"%seed)
        output=HERE/"repro_check"/method/("seed_%d"%seed)/condition if phase=="repro" else run/"eval_supplement"/condition
        assert not output.exists(),"Refusing existing output: "+str(output)
        cmd=[sys.executable,"-B",str(HERE/"evaluate.py"),"--method",method,"--seed",str(seed),"--run-dir",str(run),
             "--condition",condition,"--phase",phase,"--checkpoint-iteration","3000","--num-envs","512","--steps","1500", "--command-protocol","v3","--expected-code-hash",code["code_hash"]]
        return dict(method=method,seed=seed,condition=condition,phase=phase,output=str(output),command=cmd)
    for seed in protocol["training_seeds"]:
        for method in protocol["methods"]:
            for condition in protocol["conditions"]:
                formal.append(job(method,seed,condition,"formal"))
    starts=[]
    for path in ANALYSIS.glob("scheduler_*.jsonl"):
        starts.extend(r for r in (json.loads(line) for line in path.read_text().splitlines()) if r["kind"]=="START")
    repro=[]
    for registered in protocol["reproduction"]["tasks"]:
        r=job(registered["method"],1,registered["condition"],"repro")
        baseline="nominal" if r["condition"]=="nominal" else "push_disturbance"
        old=RUNS/r["method"]/"seed_1"/"eval"/baseline
        r["gpu"]=next(s["gpu"] for s in starts if s["output"]==str(old))
        assert r["gpu"] in GPUS[:3]
        r["reference"]=str(old)
        repro.append(r)
    protected={p:v["sha256"] for p,v in read_json(ANALYSIS/"input_manifest.json").items()}
    files=[p for p in ANALYSIS.iterdir() if p.is_file()]+list((ANALYSIS/"figs").glob("*"))
    for method in protocol["methods"]:
        for seed in protocol["training_seeds"]:
            files.extend(p for p in (RUNS/method/("seed_%d"%seed)/"eval").rglob("*") if p.is_file())
    protected.update({str(p):sha(p) for p in files})
    write_json(HERE/"protected_inputs.json",protected)
    evaluator_files=("evaluate.py","common.py","supplement_metrics.py","run_supplement.py")
    write_json(HERE/"evaluation_source_freeze.json",dict(frozen_at=datetime.datetime.now().isoformat(),
        files={name:sha(HERE/name) for name in evaluator_files},primary_source=code))
    with (HERE/"evaluate_vs_primary.diff").open("x") as stream:
        stream.writelines(difflib.unified_diff((ROOT/"scripts/unified_eval.py").read_text().splitlines(True),
            (HERE/"evaluate.py").read_text().splitlines(True),fromfile="scripts/unified_eval.py (unchanged)",tofile="supplement/evaluate.py"))
    plan=dict(formal=formal,reproduction=repro,protocol_hash=sha(HERE/"protocol.json"),baseline_code_hash=code["code_hash"])
    write_json(HERE/"plan.json",plan)
    with (HERE/"eval_commands.txt").open("x") as stream:
        stream.write("\n".join(shlex.join(j["command"]) for j in formal)+"\n")
    print(json.dumps(dict(formal_tasks=len(formal),reproduction_tasks=len(repro),protected_files=len(protected),disk=space_check(plan))))


def compare_reproduction(job,protocol):
    current=read_json(Path(job["output"])/"scenario_result.json")
    previous=read_json(Path(job["reference"])/"scenario_result.json")
    comparisons=[]
    for metric in protocol["reproduction"]["metrics"]+["fall_event_count","episode_count"]:
        a,b=previous[metric],current[metric]
        equal=a==b if metric.endswith("count") else math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
        comparisons.append(dict(metric=metric,primary=a,supplement=b,difference=b-a,exact_equal=a==b,passes=equal))
    return dict(method=job["method"],seed=1,condition=job["condition"],gpu=job["gpu"],
        reference=job["reference"],output=job["output"],comparisons=comparisons,
        status="PASS" if all(r["passes"] for r in comparisons) else "FAIL")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","repro","formal"))
    args=parser.parse_args()
    protocol=verify_protocol()
    if args.action=="prepare":
        prepare(protocol)
        return
    verify_evaluation_source()
    plan=read_json(HERE/"plan.json")
    threshold=2782+2048
    if args.action=="formal":
        assert read_json(HERE/"repro_check/summary.json")["status"]=="PASS"
        threshold=read_json(HERE/"resource_measurement.json")["peak_mib"]+2048
        pending=list(plan["formal"])
        first=next(j for j in pending if j["method"]=="proposed_zero_sum" and j["seed"]==1 and j["condition"]=="push_x2.5")
        pending.remove(first);pending.insert(0,first)
        assert not (HERE/"push_check.json").exists()
    else:
        assert not (HERE/"repro_check/summary.json").exists()
        pending=list(plan["reproduction"])
    assert all(not Path(j["output"]).exists() for j in pending),"Refusing existing results"
    stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log=(HERE/("scheduler_"+args.action+"_"+stamp+".jsonl")).open("x")
    def record(kind,**values):
        row=dict(time=datetime.datetime.now().isoformat(),kind=kind,protocol_sha256=sha(HERE/"protocol.json"),**values)
        log.write(json.dumps(row)+"\n");log.flush();print(json.dumps(row),flush=True)
    running=[];completed=[];repro_comparisons=[]
    last_progress=0.;wait_since=time.monotonic()
    try:
        while pending or running:
            states,memory,processes=gpu_state()
            now=time.monotonic()
            if now-last_progress>=30:
                record("GPU_CHECK",states=states,processes=processes,required_free_mib=threshold,
                       pending=len(pending),running=len(running),completed=len(completed))
                last_progress=now
            for task in running[:]:
                task["peak"]=max(task["peak"],memory.get(task["process"].pid,0))
                code=task["process"].poll()
                if code is None:
                    continue
                task["log"].close();running.remove(task)
                job=task["job"]
                elapsed=now-task["start"]
                record("EXIT",pid=task["process"].pid,gpu=task["gpu"],output=job["output"],exit_code=code,
                       seconds=elapsed,peak_gpu_memory_mib=task["peak"])
                if code:
                    raise RuntimeError("Supplement child failed; no further evaluations launched")
                assert read_json(Path(job["output"])/"validation.json")["status"]=="PASS"
                verify_protocol();verify_evaluation_source()
                completed.append(dict(job=job,seconds=elapsed,peak_mib=task["peak"],gpu=task["gpu"]))
                threshold=max(threshold,task["peak"]+2048)
                if args.action=="repro":
                    comparison=compare_reproduction(job,protocol)
                    repro_comparisons.append(comparison)
                    write_json(HERE/"repro_check"/(job["method"]+"_"+job["condition"]+"_comparison.json"),comparison)
                    if comparison["status"]!="PASS":
                        write_json(HERE/"repro_check/summary.json",dict(status="FAIL",formal_evaluation_started=False,
                            completed=repro_comparisons,resource_measurements=completed,reason="Shared metrics do not reproduce within preregistered tolerance"))
                        raise RuntimeError("REPRODUCTION MISMATCH: STOP before formal evaluation")
                elif not (HERE/"push_check.json").exists():
                    check=read_json(Path(job["output"])/"push_samples.json")
                    assert check["condition"]=="push_x2.5" and [r["step"] for r in check["samples"]]==[100,200,700,1400]
                    write_json(HERE/"push_check.json",dict(status="PASS",protocol_sha256=sha(HERE/"protocol.json"),source=job["output"],**check))
                    actual=bytes_in(Path(job["output"]))
                    estimate=protocol["resources"]["disk_estimate_bytes"]
                    old=protocol["resources"]["historical_max_bytes"]["push_disturbance"]
                    estimate+=192*max(0,2*actual-(2*old+512*1024))
                    write_json(HERE/"disk_update.json",dict(estimated_bytes=estimate,first_x2_5_bytes=actual,passes=estimate<3000000000))
                    assert estimate<3000000000,"Updated disk estimate exceeds 3 GB"
                wait_since=now
            if args.action=="repro":
                devices=(pending[0]["gpu"],) if pending and not running else ()
            elif not (HERE/"push_check.json").exists():
                devices=("2",) if not running else ()
            else:
                devices=GPUS
            for gpu in devices:
                if not pending or any(t["gpu"]==gpu for t in running):
                    continue
                fresh,_,_=gpu_state()
                if fresh[gpu]["free_mib"]<=threshold:
                    continue
                disk=space_check(plan)
                verify_protocol()
                job=pending.pop(0)
                output=Path(job["output"]);output.mkdir(parents=True,exist_ok=False)
                stream=(output/"eval.log").open("x")
                process=subprocess.Popen(job["command"],cwd=str(ROOT),env=environment(gpu),stdout=stream,stderr=subprocess.STDOUT)
                running.append(dict(process=process,job=job,gpu=gpu,log=stream,start=time.monotonic(),peak=0))
                record("START",pid=process.pid,gpu=gpu,command=job["command"],output=job["output"],
                       free_before_mib=fresh[gpu]["free_mib"],disk=disk)
            if pending and not running and time.monotonic()-wait_since>300:
                raise RuntimeError("No eligible authorized GPU for 300 seconds")
            if running:
                space_check(plan)
            time.sleep(.5)
        if args.action=="repro":
            assert len(repro_comparisons)==4
            write_json(HERE/"repro_check/summary.json",dict(status="PASS",completed=repro_comparisons,formal_evaluation_started=False))
            write_json(HERE/"resource_measurement.json",dict(peak_mib=max(r["peak_mib"] for r in completed),tasks=completed))
        else:
            assert len(completed)==384
            write_json(HERE/"completion.json",dict(status="PASS",tasks=384,completed=completed,disk=space_check(plan)))
        record("COMPLETE",action=args.action,count=len(completed),disk=space_check(plan))
    except Exception as error:
        record("STOP",error=str(error))
        raise
    finally:
        for task in running:
            if task["process"].poll() is None:
                task["process"].terminate()
                try:
                    task["process"].wait(timeout=15)
                except subprocess.TimeoutExpired:
                    task["process"].kill();task["process"].wait()
            task["log"].close()
        log.close()


if __name__=="__main__":
    main()
