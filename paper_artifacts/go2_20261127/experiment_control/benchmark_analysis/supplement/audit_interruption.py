"""Audit a stopped queue without starting evaluations or computing partial inference."""
import collections
import datetime
import json
from pathlib import Path
import shutil
import subprocess

from common import HERE, read_json, sha, verify_protocol, verify_evaluation_source, write_csv, write_json


def main():
    protocol=verify_protocol();verify_evaluation_source()
    plan=read_json(HERE/"plan.json")
    events=[json.loads(line) for path in sorted(HERE.glob("scheduler_formal_*.jsonl")) for line in path.read_text().splitlines()]
    starts={r["output"]:r for r in events if r["kind"]=="START"}
    exits={r["output"]:r for r in events if r["kind"]=="EXIT"}
    stops=[r for r in events if r["kind"]=="STOP"]
    assert len(stops)==1 and not (HERE/"completion.json").exists()
    states=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    processes=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],text=True)
    process_ids={int(line.split(",")[1]) for line in processes.splitlines() if line.strip()}
    assert not process_ids.intersection({r["pid"] for r in starts.values()})
    from analyze import validate_job
    rows=[];validations=[]
    for job in plan["formal"]:
        path=Path(job["output"])
        start=starts.get(str(path));end=exits.get(str(path))
        if end and end["exit_code"]==0:
            status="COMPLETED"
            _,_,validation=validate_job(job,protocol)
            validations.append(validation)
        elif end:
            status="FAILED"
            assert not (path/"validation.json").exists() and not (path/"scenario_result.json").exists()
        elif start:
            status="INTERRUPTED_BY_QUEUE_STOP"
            assert not (path/"validation.json").exists()
        else:
            status="NOT_STARTED"
            assert not path.exists()
        rows.append(dict(method=job["method"],seed=job["seed"],condition=job["condition"],status=status,
            gpu=start["gpu"] if start else None,pid=start["pid"] if start else None,
            exit_code=end["exit_code"] if end else None,start_time=start["time"] if start else None,
            exit_time=end["time"] if end else None,output=str(path),
            output_bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0))
    counts=dict(collections.Counter(r["status"] for r in rows))
    assert counts==dict(COMPLETED=280,FAILED=1,INTERRUPTED_BY_QUEUE_STOP=3,NOT_STARTED=100),counts
    protected=read_json(HERE/"protected_inputs.json")
    for index,(path,expected) in enumerate(protected.items(),1):
        assert sha(Path(path))==expected,"Previously existing file changed: "+path
        if index%500==0:
            print("Protected-file hashes verified: %d/%d"%(index,len(protected)),flush=True)
    failed=next(r for r in rows if r["status"]=="FAILED")
    text=(Path(failed["output"])/"eval.log").read_text()
    assert "out of memory" in text and "illegal memory access" in text
    failed_start=starts[failed["output"]]
    gpu6_starts=[r for r in starts.values() if r["gpu"]=="6"]
    peak=read_json(HERE/"resource_measurement.json")["peak_mib"]
    assert all(r["free_before_mib"]>peak+2048 for r in gpu6_starts)
    new_bytes=sum(r["output_bytes"] for r in rows)+sum(p.stat().st_size for p in HERE.rglob("*") if p.is_file())
    result=dict(status="INCOMPLETE_STOPPED_AFTER_GPU_OOM",audited_at=datetime.datetime.now().astimezone().isoformat(),
        counts=counts,planned_tasks=384,remaining_tasks=104,protocol_hashes=read_json(HERE/"registration.json")["hashes"],
        registration_unchanged=True,evaluation_source_unchanged=True,protected_files_unchanged=len(protected),
        independent_completed_result_checks=len(validations),all_own_gpu_processes_absent=True,
        failure=failed,failed_task_free_before_mib=failed_start["free_before_mib"],measured_peak_mib=peak,required_free_mib=peak+2048,
        first_gpu6_start=gpu6_starts[0]["time"],gpu6_successful_tasks=sum(r["status"]=="COMPLETED" and r["gpu"]=="6" for r in rows),
        stopped_at=stops[0]["time"],gpu_state_at_audit=states,gpu_processes_at_audit=processes,
        total_new_bytes=new_bytes,data_free_bytes=shutil.disk_usage("/data").free,
        interim_hypothesis_tests_performed=False,reruns_after_failure=0,analysis_script_sha256=sha(Path(__file__)))
    write_csv(HERE/"task_inventory_at_stop.csv",rows)
    write_csv(HERE/"completed_validation_at_stop.csv",validations)
    write_json(HERE/"interruption.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
