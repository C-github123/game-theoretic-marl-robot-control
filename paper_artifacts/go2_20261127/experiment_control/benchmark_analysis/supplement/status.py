"""Read queue progress without touching result files or inspecting outcomes."""
import collections
import datetime
import json
import shutil
import statistics

from common import HERE


def snapshot():
    paths=sorted(HERE.glob("scheduler_formal_*.jsonl"))
    events=[]
    for path in paths:
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    starts=[e for e in events if e["kind"]=="START"]
    exits=[e for e in events if e["kind"]=="EXIT"]
    active={e["pid"]:e for e in starts}
    for e in exits:
        active.pop(e["pid"],None)
    interrupted=list(active.values()) if any(e["kind"]=="STOP" for e in events) else []
    if interrupted:
        active={}
    now=datetime.datetime.now()
    stopped=[e for e in events if e["kind"]=="STOP"]
    endpoint=datetime.datetime.fromisoformat(stopped[-1]["time"]) if stopped else now
    elapsed=(endpoint-datetime.datetime.fromisoformat(starts[0]["time"])).total_seconds() if starts else 0
    checks=[e for e in events if e["kind"]=="GPU_CHECK"]
    recent=[e for e in exits if (now-datetime.datetime.fromisoformat(e["time"])).total_seconds()<=600]
    rate=len(recent)/min(elapsed,600) if elapsed else 0
    successful=sum(e["exit_code"]==0 for e in exits)
    return dict(time=now.isoformat(),completed=successful,failed=sum(e["exit_code"]!=0 for e in exits),interrupted=len(interrupted),
        running=[dict(gpu=e["gpu"],pid=e["pid"],output=e["output"],seconds=(now-datetime.datetime.fromisoformat(e["time"])).total_seconds()) for e in active.values()],
        remaining=384-successful,elapsed_minutes=elapsed/60,remaining_minutes=None if interrupted else (384-successful)/rate/60 if rate else None,
        per_gpu={gpu:dict(completed=len(rows),median_seconds=statistics.median(e["seconds"] for e in rows),peak_mib=max(e["peak_gpu_memory_mib"] for e in rows)) for gpu in ("2","3","5","6") for rows in [[e for e in exits if e["gpu"]==gpu and e["exit_code"]==0]] if rows},
        last_gpu6=checks[-1]["states"].get("6") if checks else None,
        latest_disk=starts[-1]["disk"] if starts else None,
        data_free_bytes=shutil.disk_usage("/data").free,stops=[e for e in events if e["kind"]=="STOP"],
        complete=any(e["kind"]=="COMPLETE" for e in events))


if __name__=="__main__":
    print(json.dumps(snapshot(),indent=2))
