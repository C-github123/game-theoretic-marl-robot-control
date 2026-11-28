"""Read recovery queue progress without inspecting performance outcomes."""
import datetime
import json
import statistics

from common import HERE


def snapshot():
    events=[]
    for path in sorted(HERE.glob("scheduler_resume_*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    active={};completed=[];failed=[];stops=[];maximum=0
    for row in events:
        if row["kind"]=="START":
            assert row["gpu"]=="0" and not active
            active[row["pid"]]=row;maximum=max(maximum,len(active))
        elif row["kind"] in ("EXIT","INTERRUPTED"):
            active.pop(row["pid"],None)
            if row["kind"]=="EXIT":
                (completed if row["exit_code"]==0 else failed).append(row)
        elif row["kind"]=="STOP":
            stops.append(row)
    latest=next((r for r in reversed(events) if r["kind"]=="START"),{})
    median=statistics.median(r["seconds"] for r in completed) if completed else None
    return dict(time=datetime.datetime.now().astimezone().isoformat(),completed=280+len(completed),
        resumed_completed=len(completed),remaining=104-len(completed),failed=len(failed),
        running=[dict(pid=r["pid"],gpu=r["gpu"],output=r["output"],started=r["time"]) for r in active.values()],
        median_seconds=median,estimated_remaining_minutes=median*(104-len(completed))/60 if median else None,
        max_concurrent=maximum,latest_disk=latest.get("disk"),stops=stops,
        complete=any(r["kind"]=="COMPLETE" for r in events))


if __name__=="__main__":
    print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
