"""paper_v3 GPU-gated job queue. Re-reads jobs.json every cycle (append-only job list).

Rules: GPUs 0,1,3,4 only; <=4 of our jobs, one per card; admit only if free MiB > FREE_MIN and util < UTIL_MAX
(3 samples); /data free > 10 GiB. Never signals any process. Failed run dirs are renamed, never deleted.
"""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

CONTROL = Path(__file__).resolve().parent
ROOT = CONTROL.parents[2]
ALLOWED = ("0", "1", "2", "3", "4", "5")
MAX_JOBS = 6
FREE_MIN = 8192
UTIL_MAX = 30
UTIL_EXEMPT = ("0", "1", "3", "4")  # user 2026-11-25 15:25: memory-only admission
DISK_MIN = 10 * 1024 ** 3
MAX_ATTEMPTS = 3
STATE = CONTROL / "queue_state.json"
JOBS = CONTROL / "jobs.json"
LOGS = CONTROL / "logs"


PYTHON = Path("/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python")
SNAPSHOT = ROOT / "runs/unified_retrain/_control/20261113_coefficient_fix/snapshot"
STORAGE = Path("/data/xiuze_xia/jingwen/paper_v3_runs")


def runtime_environment(gpu):
    """Same environment as _method_v2 supervisor.runtime_environment (UUID + PCI_BUS_ID pinning)."""
    assert gpu in ALLOWED
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                                  text=True, timeout=30)
    uuid = dict(tuple(x.strip() for x in line.split(",")) for line in out.strip().splitlines())[gpu]
    cache = STORAGE / "_cache" / ("gpu_" + gpu)
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("UNIFIED_QUEUE_CONTROL", None)
    env.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               UNIFIED_WORKSPACE_ROOT=str(ROOT),
               PYTHONPATH=str(SNAPSHOT / "unified_retrain_src") + ":/data/xiuze_xia/jingwen/isaacgym/isaacgym/python",
               LD_LIBRARY_PATH=str(PYTHON.parent.parent / "lib") + ":" + env.get("LD_LIBRARY_PATH", ""),
               TORCH_EXTENSIONS_DIR=str(cache / "torch_extensions"), CUDA_CACHE_PATH=str(cache / "cuda"),
               XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache / "matplotlib"),
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2", MAX_JOBS="2", PYTHONUNBUFFERED="1",
               TMPDIR=str(cache / "tmp"))
    return env


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def event(kind, **values):
    with (CONTROL / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(time=now(), event=kind, **values)) + "\n")


def save(state):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n")
    tmp.replace(STATE)


def gpus():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True, timeout=30)
    return {i.strip(): (int(f), int(u)) for i, f, u in (line.split(",") for line in out.strip().splitlines())}


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path("/proc/%d/stat" % pid)
    return stat.exists() and stat.read_text().rsplit(") ", 1)[1].split()[0] != "Z"


def main():
    lock = (CONTROL / "scheduler.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    LOGS.mkdir(exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else dict(jobs={}, started_at=now())
    state.update(pid=os.getpid(), status="running")
    children = {}
    while True:
        jobs = json.loads(JOBS.read_text())
        if (CONTROL / "PAUSE").exists():
            state["pause_reason"] = "PAUSE file"
        else:
            state["pause_reason"] = None
        for job in jobs:
            rec = state["jobs"].setdefault(job["id"], dict(status="pending", attempts=0))
            if rec["status"] == "running":
                pid = rec["pid"]
                child = children.get(pid)
                finished = child.poll() is not None if child else not alive(pid)
                if finished:
                    if Path(job["done"]).exists():
                        rec.update(status="completed", completed_at=now())
                        event("COMPLETED", id=job["id"], gpu=rec["gpu"])
                    else:
                        rec["failures"] = rec.get("failures", []) + [dict(time=now(), gpu=rec["gpu"],
                                           returncode=child.returncode if child else None)]
                        run_dir = Path(job["run_dir"]) if job.get("run_dir") else None
                        if run_dir and run_dir.exists():
                            run_dir.rename(run_dir.with_name(run_dir.name + ".failed_%d" % rec["attempts"]))
                        rec["status"] = "failed" if rec["attempts"] >= MAX_ATTEMPTS else "pending"
                        event("FAILED", id=job["id"], attempt=rec["attempts"], final=rec["status"] == "failed")
                    children.pop(pid, None)
        running = [r for r in state["jobs"].values() if r["status"] == "running"]
        busy = {r["gpu"] for r in running}
        if not state["pause_reason"] and len(running) < MAX_JOBS and min(shutil.disk_usage("/data").free, shutil.disk_usage("/data2").free) > DISK_MIN:
            samples = [gpus()]
            for _ in range(2):
                time.sleep(2)
                samples.append(gpus())
            free_cards = [g for g in ALLOWED if g not in busy and all(s[g][0] > FREE_MIN and (g in UTIL_EXEMPT or s[g][1] < UTIL_MAX) for s in samples)]
            pending = [j for j in jobs if state["jobs"][j["id"]]["status"] == "pending"
                       and (not j.get("requires") or Path(j["requires"]).exists())]
            if free_cards and pending:
                job, gpu = pending[0], free_cards[0]
                rec = state["jobs"][job["id"]]
                rec["attempts"] += 1
                log = LOGS / ("%s.attempt%d.log" % (job["id"], rec["attempts"]))
                if job.get("run_dir"):
                    Path(job["run_dir"]).mkdir(parents=True, exist_ok=False)  # frozen trainer needs a newly reserved dir
                env = runtime_environment(gpu)
                with log.open("a") as stream:
                    child = subprocess.Popen(job["command"], cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, env=env, start_new_session=True)
                children[child.pid] = child
                rec.update(status="running", gpu=gpu, pid=child.pid, started_at=now(), log=str(log))
                event("LAUNCHED", id=job["id"], gpu=gpu, pid=child.pid, attempt=rec["attempts"])
                save(state)
                time.sleep(90 if job["id"].startswith("train_") else 15)  # let memory register before next admission
                continue
        counts = {}
        for job in jobs:
            s = state["jobs"][job["id"]]["status"]
            counts[s] = counts.get(s, 0) + 1
        state.update(counts=counts, updated_at=now())
        save(state)
        if counts.get("pending", 0) == 0 and counts.get("running", 0) == 0 and (CONTROL / "jobs.final").exists():
            state["status"] = "completed"
            save(state)
            event("QUEUE_COMPLETE", counts=counts)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
