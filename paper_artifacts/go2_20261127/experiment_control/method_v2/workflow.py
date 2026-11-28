"""Durable stage gates; no evaluation process exists during training."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from launcher import CONTROL, ROOT, PYTHON, sha


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def emit(kind, **details):
    row = dict(time=now(), event=kind, **details)
    with (CONTROL / "workflow_events.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def launch_report():
    measurement = CONTROL / "pilot_measurement.json"
    destination = CONTROL / "LAUNCH_REPORT.md"
    if not measurement.exists() or destination.exists():
        return
    pilot = json.loads(measurement.read_text())
    state = json.loads((CONTROL / "state.json").read_text())
    if not state.get("eta"):
        return
    report = (
        "# Stage 1 launch measurement\n\n"
        "Measured at: {time}\n\n"
        "Authorized physical GPUs: 0, 1 and 4, one method_v2 task each.\n"
        "All 24 runs are queued in seed-major order; this does not mean all 24 execute concurrently.\n"
        "Complete pilot: {variant}, seed {seed}, GPU {gpu}, 3000 iterations.\n"
        "Measured active duration: {minutes:.2f} minutes; peak process GPU memory: {memory} MiB.\n"
        "Estimated stage 1 training completion: {eta}. Assumes both authorized GPUs remain available; "
        "excludes evaluation, resource waiting and retries.\n"
        "Stage 1 plan SHA-256: `{plan_hash}`.\n"
    ).format(time=now(), variant=pilot["variant"], seed=pilot["seed"], gpu=pilot["gpu"],
             minutes=pilot["measured_run_seconds"] / 60, memory=pilot["peak_memory_mib"],
             eta=state["eta"]["optimistic_completion_at"], plan_hash=sha(CONTROL / "STAGE1_PLAN_v2.md"))
    with destination.open("x") as stream:
        stream.write(report)
    emit("STAGE1_QUEUE_OPEN", measured_run_seconds=pilot["measured_run_seconds"],
         peak_memory_mib=pilot["peak_memory_mib"], eta=state["eta"],
         plan_sha256=sha(CONTROL / "STAGE1_PLAN_v2.md"))


def run_step(name, script, stage):
    marker = CONTROL / ("workflow_" + name + "_complete.json")
    if marker.exists():
        return
    command = [str(PYTHON), "-B", str(CONTROL / script), "--stage", str(stage)]
    log_path = CONTROL / (name + "_" + str(time.time_ns()) + ".log")
    with log_path.open("x") as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"))
    emit("STEP_START", name=name, pid=child.pid, command=command, log=str(log_path))
    last_pause = None
    while child.poll() is None:
        if name == "stage1_training":
            launch_report()
        state_path = CONTROL / ("state.json" if stage == 1 else "stage2_state.json")
        if script == "supervisor.py" and state_path.exists():
            state = json.loads(state_path.read_text())
            reason = state.get("pause_reason")
            if reason and reason != last_pause:
                emit("TRAINING_PAUSED", stage=stage, reason=reason)
            last_pause = reason
        time.sleep(10)
    if child.returncode:
        raise RuntimeError("%s exited %s; inspect %s" % (name, child.returncode, log_path))
    atomic(marker, dict(completed_at=now(), command=command, returncode=child.returncode))
    emit("STEP_COMPLETE", name=name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    if args.detach:
        with (CONTROL / ("workflow_" + str(time.time_ns()) + ".log")).open("x") as log:
            process = subprocess.Popen([str(PYTHON), "-B", str(Path(__file__))], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"))
        print(json.dumps(dict(workflow_pid=process.pid, control=str(CONTROL))))
        return
    lock = (CONTROL / "workflow.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atomic(CONTROL / "workflow_status.json", dict(status="running", pid=os.getpid(), started_at=now()))
    try:
        run_step("stage1_preparation", "prepare.py", 1)
        run_step("stage1_training", "supervisor.py", 1)
        launch_report()
        run_step("stage1_evaluation", "eval_queue.py", 1)
        run_step("stage1_analysis", "analyze.py", 1)
        selected = json.loads((CONTROL / "stage1_selection.json").read_text())
        emit("STAGE1_REPORT_COMPLETE", selection=selected, report=str(CONTROL / "STAGE1_REPORT.md"))
        if selected["selected_variant"] is None:
            atomic(CONTROL / "workflow_status.json", dict(status="completed_no_selected_variant", completed_at=now()))
            return
        run_step("stage2_preparation", "prepare.py", 2)
        run_step("stage2_training", "supervisor.py", 2)
        run_step("stage2_evaluation", "eval_queue.py", 2)
        run_step("stage2_analysis", "analyze.py", 2)
        emit("STAGE2_REPORT_COMPLETE", report=str(CONTROL / "STAGE2_REPORT.md"))
        atomic(CONTROL / "workflow_status.json", dict(status="completed", completed_at=now()))
    except Exception as exc:
        atomic(CONTROL / "workflow_status.json", dict(status="paused_error", updated_at=now(), error=repr(exc)))
        emit("WORKFLOW_PAUSED", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
