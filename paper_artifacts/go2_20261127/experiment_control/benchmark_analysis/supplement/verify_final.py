"""Final audit of immutable inputs, scheduling, complete statistics and figures."""
import argparse
import collections
import datetime
import json
from pathlib import Path
import re
import shutil
import sys

from common import HERE, ANALYSIS, read_csv, read_json, sha, verify_protocol, verify_evaluation_source, write_json


def event_rows(pattern):
    return [json.loads(line) for path in sorted(HERE.glob(pattern)) for line in path.read_text().splitlines()]


def local_time(value):
    result=datetime.datetime.fromisoformat(value)
    return result if result.tzinfo else result.replace(tzinfo=datetime.timezone(datetime.timedelta(hours=8)))


def audit_schedule(registration,protocol):
    repro=event_rows("scheduler_repro_*.jsonl")
    formal=event_rows("scheduler_formal_*.jsonl")
    repro_start=[e for e in repro if e["kind"]=="START"]
    repro_exit=[e for e in repro if e["kind"]=="EXIT"]
    starts=[e for e in formal if e["kind"]=="START"]
    exits=[e for e in formal if e["kind"]=="EXIT"]
    assert len(repro_start)==len(repro_exit)==4 and len(starts)==284 and len(exits)==281
    assert all(e["exit_code"]==0 for e in repro_exit)
    assert sum(e["exit_code"]==0 for e in exits)==280
    failed=[e for e in exits if e["exit_code"]!=0]
    assert len(failed)==1 and failed[0]["gpu"]=="6" and failed[0]["output"].endswith("single_agent_ppo/seed_6/eval_supplement/low_friction")
    sealed=datetime.datetime.fromisoformat(registration["sealed_at"])
    assert sealed<min(local_time(e["time"]) for e in repro_start)
    assert max(local_time(e["time"]) for e in repro_exit)<min(local_time(e["time"]) for e in starts)
    assert not any(e["kind"]=="STOP" for e in repro)
    assert len([e for e in formal if e["kind"]=="STOP"])==1
    assert not any(e["kind"]=="COMPLETE" for e in formal)
    plan=read_json(HERE/"plan.json")
    assert len(set(e["output"] for e in starts))==284
    planned={j["output"]:j for j in plan["formal"]}
    active={};maximum=0;peak=read_json(HERE/"resource_measurement.json")["peak_mib"]
    gpu6_skipped_checks=0
    for event in formal:
        assert event["protocol_sha256"]==sha(HERE/"protocol.json")
        if event["kind"]=="START":
            gpu=event["gpu"];assert gpu in ("2","3","5","6") and gpu not in active
            assert event["command"]==planned[event["output"]]["command"]
            assert event["free_before_mib"]>peak+2048
            assert event["disk"]["total_new_bytes"]<3000000000
            assert min(event["disk"]["free_bytes"].values())>=5000000000
            active[gpu]=event["pid"];maximum=max(maximum,len(active))
        elif event["kind"]=="EXIT":
            assert active.pop(event["gpu"])==event["pid"]
            peak=max(peak,event["peak_gpu_memory_mib"])
        elif event["kind"]=="GPU_CHECK":
            if event["states"]["6"]["free_mib"]<=event["required_free_mib"]:
                gpu6_skipped_checks+=1
    assert len(active)==3 and maximum==4
    interrupted_pids=set(active.values())
    interrupted_outputs={e["output"] for e in starts if e["pid"] in interrupted_pids}
    first=starts[0];assert first["output"].endswith("proposed_zero_sum/seed_1/eval_supplement/push_x2.5")
    first_exit=next(e for e in exits if e["pid"]==first["pid"])
    assert all(local_time(e["time"])>local_time(first_exit["time"]) for e in starts[1:])
    from resume_supplement import verify_resume, tree_hashes
    verify_resume()
    resume=read_json(HERE/"resume_plan.json")
    resumed=event_rows("scheduler_resume_*.jsonl")
    new_starts=[e for e in resumed if e["kind"]=="START"]
    new_exits=[e for e in resumed if e["kind"]=="EXIT"]
    assert len(new_starts)==len(new_exits)==104 and all(e["exit_code"]==0 for e in new_exits)
    assert not any(e["kind"] in ("STOP","INTERRUPTED") for e in resumed)
    assert len([e for e in resumed if e["kind"]=="COMPLETE"])==1
    assert [e["output"] for e in new_starts]==[j["output"] for j in resume["pending"]]
    retained={e["output"] for e in exits if e["exit_code"]==0}
    pending={e["output"] for e in new_starts}
    assert not retained & pending and retained | pending==set(planned)
    assert resume["allowed_gpus"]==["0"] and resume["max_concurrent_tasks"]==1
    active={};resumed_maximum=0;last_time=None
    peak=read_json(HERE/"resource_measurement.json")["peak_mib"]
    for event in resumed:
        timestamp=local_time(event["time"])
        assert last_time is None or timestamp>=last_time
        last_time=timestamp
        assert event["protocol_sha256"]==sha(HERE/"protocol.json")
        assert event["resume_source_sha256"]==sha(HERE/"resume_source_freeze.json")
        if event["kind"]=="START":
            assert event["gpu"]=="0" and not active
            assert event["command"]==planned[event["output"]]["command"]
            assert event["free_before_mib"]>peak+2048
            assert event["disk"]["total_new_bytes"]<3000000000 and min(event["disk"]["free_bytes"].values())>=5000000000
            active[event["pid"]]=event["output"];resumed_maximum=max(resumed_maximum,len(active))
        elif event["kind"]=="EXIT":
            assert event["gpu"]=="0" and active.pop(event["pid"])==event["output"]
            peak=max(peak,event["peak_gpu_memory_mib"])
        elif event["kind"]=="GPU_CHECK":
            assert set(event["states"])=={"0"} and event["running"]<=1
    assert not active and resumed_maximum==1
    archives=read_json(HERE/"resume_archives.json")
    assert len(archives)==4 and {x["original"] for x in archives}==interrupted_outputs | {failed[0]["output"]}
    for item in archives:
        assert tree_hashes(Path(item["archive"]))==item["hashes"]
        assert local_time(item["moved_at"])<local_time(new_starts[0]["time"])
    preserved=read_json(HERE/"resume_preserved_results.json")
    assert set(preserved)==retained
    for path,hashes in preserved.items():
        assert tree_hashes(Path(path))==hashes
    seal=read_json(HERE/"interruption_artifact_manifest.json")
    for name,expected in seal["file_sha256"].items():
        backups={"report.md":"report_interrupted_20261122_182614.md",
            "build_report.py":"prepare_incomplete_20261122_182817/build_report_before_resume.py",
            "verify_final.py":"prepare_incomplete_20261122_182817/verify_final_before_resume.py"}
        path=HERE/backups.get(name,name)
        assert sha(path)==expected,"Interruption evidence changed: "+name
    return dict(formal_starts=len(starts)+len(new_starts),formal_zero_exits=384,reproduction_zero_exits=len(repro_exit),
        sealed_before_first_evaluation=True,formal_after_reproduction_gate=True,amplitude_check_before_expansion=True,
        original_max_own_concurrent=maximum,resumed_max_own_concurrent=resumed_maximum,max_own_per_gpu=1,
        original_gpus_used=sorted(set(e["gpu"] for e in starts)),resumed_gpus_used=["0"],
        original_retained=280,resumed=104,original_failed=1,original_interrupted=3,archives_verified=4,retained_files_unchanged=True,
        measured_peak_mib=peak,gpu6_skipped_memory_checks=gpu6_skipped_checks,
        started=starts[0]["time"],finished=new_exits[-1]["time"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only",action="store_true",help="Read-only repeat; do not write final_verification.json")
    args=parser.parse_args()
    protocol=verify_protocol();verify_evaluation_source()
    registration=read_json(HERE/"registration.json")
    assert not list(HERE.glob("protocol_v2.*"))
    schedule=audit_schedule(registration,protocol)
    protected=read_json(HERE/"protected_inputs.json")
    for path,expected in protected.items():
        assert sha(Path(path))==expected,"Previously existing input/result changed: "+path
    completion=read_json(HERE/"completion.json")
    assert completion["status"]=="PASS" and completion["tasks"]==len(completion["completed"])==384
    repro=read_json(HERE/"repro_check/summary.json")
    assert repro["status"]=="PASS" and len(repro["completed"])==4
    assert all(c["passes"] and c["exact_equal"] and c["difference"]==0 for r in repro["completed"] for c in r["comparisons"])
    assert read_json(HERE/"push_check.json")["status"]=="PASS"
    plan=read_json(HERE/"plan.json")
    validation=read_csv(HERE/"validation.csv");assert len(validation)==384
    key=lambda r:(r["method"],int(r["seed"]),r["condition"])
    validations={key(r):r for r in validation}
    for job in plan["formal"]:
        row=validations[key(job)];path=Path(job["output"])
        assert row["status"]=="PASS" and row["scenario_sha256"]==sha(path/"scenario_result.json")
        assert read_json(path/"validation.json")["status"]=="PASS"
    seeds=read_csv(HERE/"seed_metrics.csv");assert len(seeds)==6528
    groups=collections.defaultdict(list)
    for row in seeds:
        groups[(row["method"],row["condition"],row["metric"])].append(int(row["seed"]))
    assert len(groups)==816 and all(sorted(v)==list(range(1,9)) for v in groups.values())
    summary=read_csv(HERE/"descriptive_statistics.csv");assert len(summary)==816
    assert all(r["n_total"]=="8" for r in summary)
    comparisons=read_csv(HERE/"comparisons.csv");assert len(comparisons)==714
    primary=read_csv(HERE/"primary_comparisons.csv");secondary=read_csv(HERE/"secondary_comparisons.csv")
    assert len(primary)==42 and len(secondary)==630
    assert sum(r["registered_hypothesis"]=="True" for r in comparisons)==672
    for row in primary+secondary:
        assert row["holm_global_m"]=="672"
        if row["status"]=="OK":
            assert row["permutations"]=="12870" and row["n_proposed"]==row["n_other"]=="8"
            assert float(row["holm_global_p"])>=672*2/12870-1e-12
        else:
            assert row["status"]=="NOT_TESTABLE" and row["permutation_p"]==row["holm_global_p"]==""
    assert all(r["holm_primary_m"]=="42" for r in primary)
    assert len(read_csv(HERE/"termination_seed_counts.csv"))==384
    assert len(read_csv(HERE/"legacy_x1_termination_counts.csv"))==64
    intensity=read_csv(HERE/"push_intensity_seed_values.csv");assert len(intensity)==256
    assert sum(r["dataset"]=="primary_reused" for r in intensity)==64
    manifest=read_json(HERE/"statistics_manifest.json")
    assert manifest["analysis_source_sha256"]==sha(HERE/"analyze.py")
    assert read_json(HERE/"report_findings.json")["report_source_sha256"]==sha(HERE/"build_report.py")
    sys.path.insert(0,str(ANALYSIS/"dependency_overlay"))
    from PIL import Image, ImageStat
    assert len(manifest["figure_paths"])==13
    figure_checks=[]
    for filename in manifest["figure_paths"]:
        path=HERE/filename
        with Image.open(path) as im:
            assert im.width>800 and im.height>600 and max(ImageStat.Stat(im.convert("RGB")).stddev)>10
        assert path.with_suffix(".pdf").stat().st_size>1000
        figure_checks.append(dict(path=filename,sha256=sha(path),nonblank=True))
    report=(HERE/"report.md").read_text()
    for reference in re.findall(r"\]\(([^)]+)\)",report):
        assert (HERE/reference).is_file(),reference
    assert "本补充实验是在看过主评测结果后设计的；推扰档位在运行前固定，未根据结果调整。" in report
    assert (HERE/"commands.md").is_file()
    total=sum(p.stat().st_size for p in HERE.rglob("*") if p.is_file())+sum(p.stat().st_size for job in plan["formal"] for p in Path(job["output"]).rglob("*") if p.is_file())
    total+=sum(p.stat().st_size for item in read_json(HERE/"resume_archives.json") for p in Path(item["archive"]).rglob("*") if p.is_file())
    free=shutil.disk_usage("/data").free
    assert total<3000000000 and free>=5000000000
    result=dict(status="PASS",verified_at=datetime.datetime.now().astimezone().isoformat(),
        protocol_hashes=registration["hashes"],protected_files_unchanged=len(protected),schedule=schedule,
        formal_results=384,seed_metric_rows=len(seeds),descriptive_rows=len(summary),primary_hypotheses=42,global_hypotheses=672,
        all_eight_seeds_retained=True,new_bytes=total,data_free_bytes=free,figures=figure_checks,
        analysis_scripts={p.name:sha(p) for p in HERE.glob("*.py")},report_sha256=sha(HERE/"report.md"),commands_sha256=sha(HERE/"commands.md"))
    if not args.check_only:
        write_json(HERE/"final_verification.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
