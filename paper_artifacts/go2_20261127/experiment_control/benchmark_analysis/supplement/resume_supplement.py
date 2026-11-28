"""One authorized infrastructure restart, with unchanged evaluator and retained results."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import shlex
import subprocess
import time

from common import HERE, ROOT, read_csv, read_json, sha, verify_protocol, verify_evaluation_source, write_json
from run_supplement import environment, bytes_in, space_check

# User-mandated recovery constraint: this queue may use only GPU 0 and one
# evaluation process at a time.  Do not reintroduce the interrupted queue's
# multi-GPU dispatch here.
GPUS=("0",)


def now():
    return datetime.datetime.now().astimezone().isoformat()


def tree_hashes(path):
    return {str(p.relative_to(path)):sha(p) for p in sorted(path.rglob("*")) if p.is_file()}


def resource_state():
    output=subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    states={}
    for row in csv.reader(output.splitlines()):
        gpu,uuid,used,free,util=[x.strip() for x in row]
        states[gpu]=dict(uuid=uuid,used_mib=int(used),free_mib=int(free),utilization=int(util))
    assert set(states)==set(GPUS)
    processes=subprocess.check_output(["nvidia-smi","--id=0","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],text=True)
    memory={}
    for row in csv.reader(processes.splitlines()):
        if len(row)==3:
            try:
                memory[int(row[1])]=int(row[2])
            except ValueError:
                pass
    return states,memory,processes


def disk_check(plan,archives):
    result=space_check(plan)
    result["archive_bytes"]=sum(bytes_in(Path(r["archive"])) for r in archives)
    result["total_new_bytes"]+=result["archive_bytes"]
    assert result["total_new_bytes"]<3000000000,"Disk output limit reached"
    return result


def verify_resume():
    verify_protocol();verify_evaluation_source()
    frozen=read_json(HERE/"resume_source_freeze.json")
    for name,expected in frozen.items():
        assert sha(HERE/name)==expected,"Resume infrastructure changed: "+name


def prepare():
    verify_protocol();verify_evaluation_source()
    assert (HERE/"DEVIATIONS.md").is_file()
    assert not (HERE/"resume_plan.json").exists()
    assert not list(HERE.glob("scheduler_resume_*.jsonl"))
    seal=read_json(HERE/"interruption_artifact_manifest.json")
    for name,expected in seal["file_sha256"].items():
        assert sha(HERE/name)==expected,"Stopped archive changed: "+name
    plan=read_json(HERE/"plan.json")
    inventory=read_csv(HERE/"task_inventory_at_stop.csv")
    by_output={r["output"]:r for r in inventory}
    pending=[];preserved={};completed=[];archives=[]
    stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    old_events=[json.loads(line) for p in HERE.glob("scheduler_formal_*.jsonl") for line in p.read_text().splitlines()]
    old_exits={r["output"]:r for r in old_events if r["kind"]=="EXIT" and r["exit_code"]==0}
    checked={(r["method"],int(r["seed"]),r["condition"]):r["scenario_sha256"] for r in read_csv(HERE/"completed_validation_at_stop.csv")}
    for job in plan["formal"]:
        path=Path(job["output"]);row=by_output[str(path)]
        if row["status"]=="COMPLETED":
            assert sha(path/"scenario_result.json")==checked[(job["method"],job["seed"],job["condition"])]
            assert read_json(path/"validation.json")["status"]=="PASS"
            preserved[str(path)]=tree_hashes(path)
            end=old_exits[str(path)]
            completed.append(dict(job=job,seconds=end["seconds"],peak_mib=end["peak_gpu_memory_mib"],gpu=end["gpu"],attempt="original"))
        else:
            assert row["status"] in ("FAILED","INTERRUPTED_BY_QUEUE_STOP","NOT_STARTED")
            pending.append(job)
            if row["status"]=="NOT_STARTED":
                assert not path.exists()
            else:
                assert path.is_dir() and not (path/"validation.json").exists()
                destination=path.parent/("_archive_"+stamp)/path.name
                assert not destination.exists()
                archives.append(dict(original=str(path),archive=str(destination),status=row["status"],hashes=tree_hashes(path)))
    assert len(completed)==280 and len(pending)==104 and len(archives)==4
    disk=disk_check(plan,[])
    sizes={(j["method"],j["condition"]):max(bytes_in(Path(k["output"])) for k in plan["formal"]
        if k["method"]==j["method"] and k["condition"]==j["condition"] and str(k["output"]) in preserved) for j in pending}
    estimated=disk["total_new_bytes"]+sum(2*sizes[j["method"],j["condition"]]+512*1024 for j in pending)+20*1024*1024
    assert estimated<3000000000,"Estimated total exceeds 3 GB"
    write_json(HERE/"resume_preserved_results.json",preserved)
    write_json(HERE/"resume_plan.json",dict(prepared_at=now(),stamp=stamp,allowed_gpus=list(GPUS),pending=pending,retained=completed,
        archives=archives,original_protocol_sha256=sha(HERE/"protocol.json"),deviations_sha256=sha(HERE/"DEVIATIONS.md"),
        estimated_total_bytes=estimated,disk_estimate_basis="twice largest completed output per method and condition, plus 0.5 MiB per task and 20 MiB analysis",
        disk_before=disk,one_attempt_per_pending_task=True,max_concurrent_tasks=1))
    moved=[]
    for item in archives:
        original,destination=Path(item["original"]),Path(item["archive"])
        destination.parent.mkdir(parents=True,exist_ok=True)
        assert original.stat().st_dev==destination.parent.stat().st_dev,"Archive must remain on the same filesystem"
        original.rename(destination)
        assert tree_hashes(destination)==item["hashes"] and not original.exists()
        moved.append(dict(**item,moved_at=now()))
    write_json(HERE/"resume_archives.json",moved)
    with (HERE/"resume_commands.txt").open("x") as stream:
        stream.write("\n".join(shlex.join(j["command"]) for j in pending)+"\n")
    frozen=("resume_supplement.py","DEVIATIONS.md","resume_plan.json","resume_archives.json","resume_preserved_results.json")
    write_json(HERE/"resume_source_freeze.json",{name:sha(HERE/name) for name in frozen})
    print(json.dumps(dict(status="PREPARED",retained=280,pending=104,archived=4,estimated_total_bytes=estimated,disk=disk_check(plan,moved)),ensure_ascii=False),flush=True)


def run():
    verify_resume()
    resume=read_json(HERE/"resume_plan.json");plan=read_json(HERE/"plan.json")
    assert GPUS==("0",) and resume["allowed_gpus"]==["0"] and resume["max_concurrent_tasks"]==1
    assert not list(HERE.glob("scheduler_resume_*.jsonl")),"One authorized attempt only; do not retry a stopped queue"
    assert not (HERE/"completion.json").exists()
    pending=list(resume["pending"]);completed=list(resume["retained"])
    assert all(not Path(j["output"]).exists() for j in pending)
    archives=read_json(HERE/"resume_archives.json")
    stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log=(HERE/("scheduler_resume_"+stamp+".jsonl")).open("x")
    def record(kind,**values):
        row=dict(time=now(),kind=kind,protocol_sha256=sha(HERE/"protocol.json"),resume_source_sha256=sha(HERE/"resume_source_freeze.json"),**values)
        log.write(json.dumps(row)+"\n");log.flush();print(json.dumps(row),flush=True)
    running=[];last_progress=0.;wait_since=time.monotonic()
    threshold=read_json(HERE/"resource_measurement.json")["peak_mib"]+2048
    try:
        while pending or running:
            states,memory,processes=resource_state();current=time.monotonic()
            if current-last_progress>=30:
                record("GPU_CHECK",states=states,processes=processes,required_free_mib=threshold,pending=len(pending),running=len(running),completed=len(completed),resumed_completed=len(completed)-280)
                last_progress=current
            for task in running[:]:
                task["peak"]=max(task["peak"],memory.get(task["process"].pid,0))
                code=task["process"].poll()
                if code is None:
                    continue
                task["log"].close();running.remove(task)
                job=task["job"];elapsed=current-task["start"]
                record("EXIT",pid=task["process"].pid,gpu=task["gpu"],output=job["output"],exit_code=code,seconds=elapsed,peak_gpu_memory_mib=task["peak"])
                if code:
                    raise RuntimeError("Authorized resumed task failed; no further retry or launch")
                assert read_json(Path(job["output"])/"validation.json")["status"]=="PASS"
                verify_resume()
                completed.append(dict(job=job,seconds=elapsed,peak_mib=task["peak"],gpu=task["gpu"],attempt="authorized_resume"))
                threshold=max(threshold,task["peak"]+2048);wait_since=current
            for gpu in GPUS:
                if not pending or running:
                    continue
                fresh,_,_=resource_state()
                if fresh[gpu]["free_mib"]<=threshold:
                    continue
                disk=disk_check(plan,archives);verify_resume()
                job=pending.pop(0);output=Path(job["output"])
                output.mkdir(parents=True,exist_ok=False)
                stream=(output/"eval.log").open("x")
                env=environment(gpu);assert env["CUDA_VISIBLE_DEVICES"]==gpu and gpu in GPUS
                process=subprocess.Popen(job["command"],cwd=str(ROOT),env=env,stdout=stream,stderr=subprocess.STDOUT)
                running.append(dict(process=process,job=job,gpu=gpu,log=stream,start=time.monotonic(),peak=0))
                record("START",pid=process.pid,gpu=gpu,command=job["command"],output=job["output"],free_before_mib=fresh[gpu]["free_mib"],disk=disk)
            if pending and not running and time.monotonic()-wait_since>300:
                raise RuntimeError("No authorized GPU with enough free memory for 300 seconds")
            if running:
                disk_check(plan,archives)
            time.sleep(.5)
        assert len(completed)==384 and len({r["job"]["output"] for r in completed})==384
        for path,expected in read_json(HERE/"resume_preserved_results.json").items():
            assert tree_hashes(Path(path))==expected,"Retained completed result changed: "+path
        for item in archives:
            assert tree_hashes(Path(item["archive"]))==item["hashes"]
        verify_resume()
        write_json(HERE/"completion.json",dict(status="PASS",tasks=384,completed=completed,disk=disk_check(plan,archives),
            original_retained=280,resumed=104,infrastructure_deviation="DEVIATIONS.md",retained_files_unchanged=True,archives_verified=True))
        record("COMPLETE",count=384,resumed=104,disk=disk_check(plan,archives))
    except BaseException as error:
        record("STOP",error=repr(error),pending=len(pending),completed=len(completed))
        raise
    finally:
        for task in running:
            if task["process"].poll() is None:
                task["process"].terminate()
                try:
                    task["process"].wait(timeout=15)
                except subprocess.TimeoutExpired:
                    task["process"].kill();task["process"].wait()
            record("INTERRUPTED",pid=task["process"].pid,gpu=task["gpu"],output=task["job"]["output"],exit_code=task["process"].returncode)
            task["log"].close()
        log.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run"))
    args=parser.parse_args()
    prepare() if args.action=="prepare" else run()
