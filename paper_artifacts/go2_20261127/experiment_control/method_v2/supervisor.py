"""Outcome-blind training queue adapted from confirm_lowfric_v1/supervisor_3gpu.py."""
import argparse
import csv
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from launcher import CONTROL, ROOT, SNAPSHOT, EXPECTED_HASH, PYTHON, sha, verify

GPUS = ("0", "1", "2", "5")
MONITOR_GPUS = ("0", "1", "2", "3", "5")
MAX_CONCURRENT_TRAINING = 4
STORAGE = Path("/data/xiuze_xia/jingwen/method_v2_runs")
GIB = 1024 ** 3
PILOT_MIN_SECONDS = 180
PILOT_MIN_ITERATIONS = 100
PILOT_MIN_SAMPLES = 3
STAGE = 1
STATE_PATH = CONTROL / "state.json"
PLAN_PATH = CONTROL / "run_plan.json"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def event(kind, **data):
    with (CONTROL / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(time=now(), stage=STAGE, event=kind, **data)) + "\n")
    print(now(), kind, json.dumps(data), flush=True)


def deviation(message):
    with (CONTROL / "DEVIATIONS.md").open("a") as stream:
        stream.write("\n- " + now() + " [stage %d]: " % STAGE + message + "\n")
    event("DEVIATION", message=message)


def registration_path():
    return CONTROL / ("STAGE1_PLAN.md" if STAGE == 1 else "STAGE2_PREREGISTRATION.md")


def identity(pid):
    try:
        fields = Path("/proc/%d/stat" % pid).read_text().rsplit(") ", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def inventory():
    output = subprocess.check_output([
        "nvidia-smi", "-i", ",".join(GPUS),
        "--query-gpu=index,uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    result = {}
    for gpu, uuid, free, utilization in csv.reader(output.splitlines()):
        result[gpu.strip()] = dict(uuid=uuid.strip(), free_mib=int(free),
                                  utilization=int(utilization), compute_pids=[])
    assert set(result) == set(GPUS)
    apps = subprocess.check_output([
        "nvidia-smi", "-i", ",".join(GPUS),
        "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    for row in csv.reader(apps.splitlines()):
        if len(row) == 2 and row[1].strip().isdigit():
            for info in result.values():
                if info["uuid"] == row[0].strip():
                    info["compute_pids"].append(int(row[1]))
    return result


def process_memory():
    output = subprocess.check_output([
        "nvidia-smi", "-i", ",".join(MONITOR_GPUS),
        "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    values = {}
    for row in csv.reader(output.splitlines()):
        if len(row) == 2 and row[0].strip().isdigit() and row[1].strip().isdigit():
            values[int(row[0])] = int(row[1])
    return values


def disks():
    return {"/data": shutil.disk_usage("/data").free}


def disk_ok(free):
    return free["/data"] >= 10 * GIB


def runtime_environment(gpu, uuid):
    assert gpu in GPUS
    cache = STORAGE / "_cache" / ("gpu_" + gpu)
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               UNIFIED_WORKSPACE_ROOT=str(ROOT), UNIFIED_QUEUE_CONTROL=str(CONTROL),
               PYTHONPATH=str(SNAPSHOT / "unified_retrain_src") + ":/data/xiuze_xia/jingwen/isaacgym/isaacgym/python",
               LD_LIBRARY_PATH=str(PYTHON.parent.parent / "lib") + ":" + env.get("LD_LIBRARY_PATH", ""),
               TORCH_EXTENSIONS_DIR=str(cache / "torch_extensions"), CUDA_CACHE_PATH=str(cache / "cuda"),
               XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache / "matplotlib"),
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2", MAX_JOBS="2", PYTHONUNBUFFERED="1",
               TMPDIR=str(cache / "tmp"))
    return env


def validate_registration():
    registration = registration_path()
    expected = registration.with_suffix(".sha256").read_text().split()[0]
    assert sha(registration) == expected
    assert not registration.stat().st_mode & 0o222
    verify()
    preflight_name = "PREFLIGHT_COMPLETE.json" if STAGE == 1 else "STAGE2_PREFLIGHT_COMPLETE.json"
    preflight = json.loads((CONTROL / preflight_name).read_text())
    assert preflight["status"] == "PASS", "Configuration preflight must pass"
    assert preflight["run_plan_sha256"] == sha(PLAN_PATH)
    implementation = CONTROL / "IMPLEMENTATION_MANIFEST.json"
    if implementation.exists():
        for name, expected_sha in json.loads(implementation.read_text())["files"].items():
            assert sha(CONTROL / name) == expected_sha, "Implementation changed: " + name


def required_memory(state):
    return max(8192, state["peak_memory_mib"] + 2048) if state["pilot"].get("calibrated") else 20480


def active_jobs(state):
    jobs = list(state["jobs"])
    # The shared supervisor lock prevents two writers; count both stages defensively.
    for filename in ("state.json", "stage2_state.json"):
        path = CONTROL / filename
        if path != STATE_PATH and path.exists():
            jobs.extend(json.loads(path.read_text())["jobs"])
    return [job for job in jobs if job["status"] in ("running", "launching")]


def launch_gpus(state):
    return GPUS


def can_launch(state, gpu):
    active = active_jobs(state)
    return (gpu in GPUS and gpu in launch_gpus(state)
            and len(active) < MAX_CONCURRENT_TRAINING
            and not any(job["gpu"] == gpu for job in active)
            and len({job["gpu"] for job in active} | {gpu}) <= MAX_CONCURRENT_TRAINING)


def migrate_gpu_policy(state):
    previous = state.get("allowed_gpus")
    assert previous in (["1", "4"], ["0", "1", "4"], ["2", "3", "4"],
                        ["2", "3", "4", "5"], list(GPUS))
    if previous != list(GPUS):
        retained = [dict(order=job["order"], gpu=job["gpu"], pid=job.get("pid"),
                         process_identity=job.get("process_identity"))
                    for job in state["jobs"] if job["status"] in ("running", "launching")]
        state["gpu_policy_migration"] = dict(time=now(), previous_allowed_gpus=previous,
                                            retained_jobs=retained)
        state["allowed_gpus"] = list(GPUS)
        deviation("User-authorized dispatch GPU migration %s -> %s; retained processes unchanged: %s. "
                  "Maximum 4 concurrent training jobs/GPUs across stages, including the retained "
                  "GPU 3 training until natural completion. New work is limited to GPU 0/1/2/5; "
                  "GPU 3 drains and GPU 4/6/7 are forbidden. Registered plans unchanged."
                  % (previous, list(GPUS), retained))
    state["max_concurrent_training"] = MAX_CONCURRENT_TRAINING
    state["max_occupied_gpus"] = MAX_CONCURRENT_TRAINING


def admit(info, free, required):
    return (disk_ok(free) and info["utilization"] < 30 and info["free_mib"] > required)


def launch(job, gpu, state, processes, manifest):
    assert gpu in GPUS, "GPU is not authorized"
    assert can_launch(state, gpu), "GPU drain, per-card, or global concurrency guard"
    validate_registration()
    run = Path(job["run_dir"])
    physical = STORAGE / job["variant"] / ("seed_%d" % job["seed"])
    assert run.resolve() == physical == Path(job["physical_run_dir"])
    assert not run.exists() and not run.is_symlink(), "Refusing existing run: " + str(run)
    free, fresh, required = disks(), inventory()[gpu], required_memory(state)
    if not admit(fresh, free, required):
        event("SKIP_GPU", gpu=gpu, required_free_mib=required, observed=fresh, disk_free=free)
        return False
    assert can_launch(state, gpu), "GPU admission changed before launch"
    environment = runtime_environment(gpu, fresh["uuid"])
    job["attempt"] += 1
    command = [str(PYTHON), "-B", str(CONTROL / "launcher.py"), "--variant", job["variant"],
               "--method", job["method"], "--seed", str(job["seed"]), "--run-dir", str(run),
               "--iterations", "3000", "--num-envs", "4096", "--expected-code-hash", EXPECTED_HASH]
    launch_record = dict(time=now(), gpu=gpu, gpu_uuid=fresh["uuid"], command=command,
                         code_hash=EXPECTED_HASH, snapshot=str(SNAPSHOT), attempt=job["attempt"],
                         resource_check=fresh, required_free_mib=required,
                         launcher_sha256=sha(CONTROL / "launcher.py"),
                         supervisor_sha256=sha(Path(__file__)), stage=STAGE,
                         registration_sha256=sha(registration_path()),
                         variant=job["variant"], seed=job["seed"])
    job.update(status="launching", gpu=gpu, pid=None, launch_intent=launch_record)
    atomic(STATE_PATH, state)
    try:
        run.mkdir(exist_ok=False)
        atomic(run / "launch.json", launch_record)
        atomic(run / "provenance.json", dict(source_sha256_manifest=manifest["files"], **launch_record))
        with (run / "train.log").open("x") as log:
            process = subprocess.Popen(command, cwd=str(ROOT), env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
    except OSError as exc:
        finish(job, state, None, ("launch_oserror_%s: %s" % (exc.errno, exc), exc.errno in (11, 12, 24, 28, 122)))
        atomic(STATE_PATH, state)
        return False
    job.update(status="running", gpu=gpu, pid=process.pid, process_identity=identity(process.pid),
               started_at=now(), started_epoch=time.time(), peak_memory_mib=0, iteration=0,
               disk_suspended=False, paused_seconds=0)
    processes[job["order"]] = process
    if not state["pilot"].get("calibrated"):
        state["pilot"] = dict(calibrated=False, order=job["order"], started_epoch=time.time(),
                              peak_memory_mib=0, samples=0, elapsed_seconds=0)
    atomic(STATE_PATH, state)
    event("START", order=job["order"], variant=job["variant"], seed=job["seed"], gpu=gpu,
          pid=process.pid, attempt=job["attempt"])
    return True


def completion(job):
    run = Path(job["run_dir"])
    marker = run / "RUN_COMPLETE.json"
    if not marker.exists():
        return False
    done = json.loads(marker.read_text())
    assert (done["method"], done["seed"], done["iteration"], done["code_hash"]) == (
        job["method"], job["seed"], 3000, EXPECTED_HASH)
    assert sha(run / "model_3000.pt") == done["checkpoint_sha256"]
    assert json.loads((run / "source_manifest.json").read_text())["code_hash"] == EXPECTED_HASH
    diagnostics = json.loads((run / "q_distribution_summary.json").read_text())
    assert diagnostics["closed"] is True and diagnostics["exact_quantiles"] is True
    assert diagnostics["count"] > 0
    resolved = json.loads((run / "method_v2_config.json").read_text())
    assert (resolved["variant"], resolved["method"], resolved["seed"]) == (
        job["variant"], job["method"], job["seed"])
    job["completion"] = done
    return True


def failure_reason(job, returncode):
    path = Path(job["run_dir"]) / "train.log"
    tail = ""
    if path.exists():
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 131072))
            tail = stream.read().decode(errors="replace").lower()
    for reason, patterns in (
        ("out_of_memory", ("cuda out of memory", "cuda error: out of memory", "cudamalloc failed", "cannot allocate memory")),
        ("disk_full", ("no space left on device", "disk quota exceeded")),
        ("driver_error", ("cuda driver", "driver shutting down", "gpu has fallen off", "unrecognized error code")),
    ):
        if any(pattern in tail for pattern in patterns):
            return reason, True
    if returncode in (-signal.SIGKILL, -signal.SIGTERM, -signal.SIGHUP):
        return "externally_signalled_%d" % (-returncode), True
    return "unclassified_exit_%s" % returncode, False


def finish(job, state, returncode, failure_override=None):
    try:
        completed = completion(job)
        if completed:
            assert returncode in (0, None), "Post-checkpoint launcher failure: exit %s" % returncode
    except Exception as exc:
        message = "Completion validation for %s seed %s failed: %s: %s; preserve completed model, no retraining" % (
            job["variant"], job["seed"], type(exc).__name__, exc)
        if state.get("fatal_pause") != message:
            deviation(message)
        state["fatal_pause"] = message
        raise
    if completed:
        elapsed = time.time() - job["started_epoch"]
        pilot = state["pilot"]
        if pilot.get("order") == job["order"] and not pilot.get("full_run_measured"):
            assert job["peak_memory_mib"] > 0, "Pilot GPU memory was not measured"
        job.update(status="completed", completed_at=now(), elapsed_seconds=elapsed,
                   active_seconds=elapsed-job.get("paused_seconds", 0), returncode=returncode, iteration=3000)
        event("COMPLETE", order=job["order"], variant=job["variant"], seed=job["seed"], seconds=elapsed)
        if pilot.get("order") == job["order"] and not pilot.get("full_run_measured"):
            pilot.update(calibrated=True, calibrated_at=now(), elapsed_seconds=elapsed,
                         measured_run_seconds=job["active_seconds"], peak_memory_mib=job["peak_memory_mib"],
                         measured_iterations=3000, gpu=job["gpu"], variant=job["variant"], seed=job["seed"],
                         calibration_kind="complete_run", full_run_measured=True)
            atomic(CONTROL / ("pilot_measurement.json" if STAGE == 1 else "stage2_pilot_measurement.json"), pilot)
            event("PILOT_COMPLETE", **pilot)
        return
    reason, infrastructure = failure_override or failure_reason(job, returncode)
    failure = dict(time=now(), attempt=job["attempt"], reason=reason, returncode=returncode,
                   infrastructure=infrastructure)
    job["failures"].append(failure)
    job.update(status="failed", returncode=returncode)
    deviation("Run %s seed %s attempt %s failed: %s. No evaluation outcome inspected." % (
        job["variant"], job["seed"], job["attempt"], reason))
    if infrastructure and job["attempt"] == 1:
        archive = STORAGE / "_failed_attempts" / (
            "%s_seed_%s_attempt_1_%s" % (job["variant"], job["seed"], time.time_ns()))
        try:
            archive.parent.mkdir(parents=True, exist_ok=True)
            assert not archive.exists()
            if Path(job["run_dir"]).exists():
                Path(job["run_dir"]).rename(archive)
                failure["archive"] = str(archive)
            stop = CONTROL / "GLOBAL_STOP_REQUEST.json"
            if stop.exists() and json.loads(stop.read_text()).get("run") in (job["run_dir"], job["physical_run_dir"]):
                stop.rename(CONTROL / ("archived_stop_%d_%d.json" % (job["order"], time.time_ns())))
        except Exception as exc:
            state["fatal_pause"] = "Failure archival for %s seed %s requires review: %s: %s" % (
                job["variant"], job["seed"], type(exc).__name__, exc)
            failure["archival_error"] = repr(exc)
            deviation(state["fatal_pause"])
            return
        job.update(status="pending", gpu=None, pid=None)
        deviation("Preserved failed attempt at %s; one fresh restart queued with identical seed/config." % archive)
    else:
        state["fatal_pause"] = "Run %s seed %s requires review: %s" % (job["variant"], job["seed"], reason)


def sample(job, state, memory):
    used = memory.get(job["pid"], 0)
    job["peak_memory_mib"] = max(job["peak_memory_mib"], used)
    state["peak_memory_mib"] = max(state["peak_memory_mib"], used)
    progress = Path(job["run_dir"]) / "progress.json"
    if progress.exists():
        job["iteration"] = json.loads(progress.read_text())["iteration"]
    pilot = state["pilot"]
    if pilot.get("order") == job["order"] and not pilot.get("calibrated"):
        elapsed = time.time()-pilot["started_epoch"]
        active_seconds = elapsed-job.get("paused_seconds", 0)
        if job.get("disk_suspended"):
            active_seconds -= time.time()-job["disk_suspended_epoch"]
        pilot.update(elapsed_seconds=elapsed,
                     peak_memory_mib=job["peak_memory_mib"], samples=pilot["samples"]+1,
                     current_iteration=job["iteration"])
        if (active_seconds >= PILOT_MIN_SECONDS and job["iteration"] >= PILOT_MIN_ITERATIONS
                and pilot["samples"] >= PILOT_MIN_SAMPLES and job["peak_memory_mib"] > 0
                and not job.get("disk_suspended")):
            # Resource admission needs observed throughput/memory, not a final checkpoint.
            pilot.update(calibrated=True, calibrated_at=now(), calibration_kind="resource_sample",
                         full_run_measured=False, sampled_active_seconds=active_seconds,
                         estimated_run_seconds=active_seconds*3000/job["iteration"],
                         gpu=job["gpu"], variant=job["variant"], seed=job["seed"])
            filename = "pilot_resource_measurement.json" if STAGE == 1 else "stage2_pilot_resource_measurement.json"
            atomic(CONTROL / filename, pilot)
            event("PILOT_RESOURCE_CALIBRATED", **pilot)


def suspend_owned(job, suspended):
    """Signal only a retained process identity in its independently created session."""
    if bool(job.get("disk_suspended")) == suspended:
        return
    pid = job["pid"]
    if not job.get("process_identity") or identity(pid) != job["process_identity"]:
        return
    assert job["gpu"] in MONITOR_GPUS and os.getpgid(pid) == pid
    os.killpg(pid, signal.SIGSTOP if suspended else signal.SIGCONT)
    job["disk_suspended"] = suspended
    if suspended:
        job["disk_suspended_epoch"] = time.time()
    else:
        job["paused_seconds"] += time.time() - job.pop("disk_suspended_epoch")
    event("DISK_SUSPEND" if suspended else "DISK_RESUME", pid=pid, variant=job["variant"], seed=job["seed"])


def estimate(state):
    if not state["pilot"].get("calibrated"):
        return
    pilot = state["pilot"]
    seconds = pilot.get("measured_run_seconds", pilot.get("estimated_run_seconds"))
    assert seconds is not None and seconds > 0
    completed = [row.get("active_seconds", seconds) for row in state["jobs"] if row["status"] == "completed"]
    seconds = sum(completed) / len(completed) if completed else seconds
    pending = sum(row["status"] == "pending" for row in state["jobs"])
    remaining = pending * seconds + sum(seconds * max(0, 3000-row.get("iteration", 0))/3000
        for row in state["jobs"] if row["status"] == "running")
    state["eta"] = dict(measured_mean_run_seconds=seconds if completed else None,
                        estimated_mean_run_seconds=seconds,
                        basis="completed_runs" if completed else "pilot_partial_run_extrapolation",
                        remaining_gpu_seconds=remaining,
                        optimistic_remaining_seconds=remaining / len(GPUS),
                        optimistic_completion_at=(datetime.now().astimezone() + timedelta(seconds=remaining/len(GPUS))).isoformat(timespec="seconds"),
                        assumption="Four authorized GPUs available after GPU 3 drains; excludes evaluation and retries")


def validate_plan(plan):
    jobs = plan["jobs"]
    expected = len(jobs)
    assert expected in ((24,) if STAGE == 1 else (40, 52))
    if STAGE == 2 and expected == 40:
        assert {row["variant"] for row in jobs} == {"P0_default", "C0_cooperative"}
    assert [row["order"] for row in jobs] == list(range(1, expected+1))
    assert len({(row["variant"], row["seed"]) for row in jobs}) == expected
    assert [row["seed"] for row in jobs] == sorted(row["seed"] for row in jobs)
    assert set(plan["allowed_gpus"]) in ({0, 1, 4}, {"0", "1", "4"}, {1, 4}, {"1", "4"})
    assert plan["code_hash"] == EXPECTED_HASH
    for row in jobs:
        expected_path = STORAGE / row["variant"] / ("seed_%d" % row["seed"])
        assert Path(row["run_dir"]).resolve() == expected_path == Path(row["physical_run_dir"])
        assert row["seed"] in (range(101, 105) if STAGE == 1 else range(201, 221))


def main():
    global STAGE, STATE_PATH, PLAN_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    STAGE = args.stage
    STATE_PATH = CONTROL / ("state.json" if STAGE == 1 else "stage2_state.json")
    PLAN_PATH = args.plan or CONTROL / ("run_plan.json" if STAGE == 1 else "stage2_run_plan.json")
    lock = (CONTROL / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    validate_registration()
    plan = json.loads(PLAN_PATH.read_text())
    validate_plan(plan)
    manifest = verify()
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text())
        assert state["run_plan_sha256"] == sha(PLAN_PATH)
        migrate_gpu_policy(state)
    else:
        jobs = [dict(row, status="pending", attempt=0, failures=[], gpu=None, pid=None) for row in plan["jobs"]]
        assert all(not Path(job["run_dir"]).exists() for job in jobs)
        state = dict(created_at=now(), status="running", pause_reason=None, jobs=jobs,
                     pilot=dict(calibrated=False), peak_memory_mib=0, code_hash=EXPECTED_HASH,
                     allowed_gpus=list(GPUS), bootstrapping_free_mib=20480,
                     run_plan_sha256=sha(PLAN_PATH), stage=STAGE)
        migrate_gpu_policy(state)
    state.update(supervisor_pid=os.getpid(), supervisor_started_at=now())
    processes = {}
    event("SUPERVISOR_START", pid=os.getpid(), gpus=list(GPUS), plan=str(PLAN_PATH))
    last_gate, last_save = 0, 0
    while True:
        running = [job for job in state["jobs"] if job["status"] == "running"]
        try:
            free = disks()
            state["disk_free_bytes"] = free
            low_disk = not disk_ok(free)
            if low_disk and not state.get("disk_pause"):
                deviation("Paused owned training processes: /data free space below 10 GiB: " + repr(free))
            elif not low_disk and state.get("disk_pause"):
                event("DISK_RECOVERED", free=free)
            state["disk_pause"] = low_disk
            for job in running:
                suspend_owned(job, low_disk)
            memory = process_memory() if running else {}
            for job in running:
                process = processes.get(job["order"])
                returncode = process.poll() if process else None
                alive = identity(job["pid"]) == job["process_identity"] and job["process_identity"] is not None
                if (process is not None and returncode is not None) or not alive:
                    if process and returncode is None:
                        returncode = process.wait(timeout=5)
                    finish(job, state, returncode)
                    processes.pop(job["order"], None)
                    atomic(STATE_PATH, state)
                else:
                    sample(job, state, memory)
            reasons = []
            if low_disk:
                reasons.append("/data below 10 GiB reserve; owned processes suspended")
            if state.get("fatal_pause"):
                reasons.append(state["fatal_pause"])
            if any(job["status"] == "launching" for job in state["jobs"]):
                reasons.append("Interrupted launch intent requires process reconciliation")
            if (CONTROL / "GLOBAL_STOP_REQUEST.json").exists():
                reasons.append("Frozen allocation/configuration guard requested stop")
            if (CONTROL / "PAUSE").exists():
                reasons.append("Operator PAUSE file")
            state["pause_reason"] = "; ".join(reasons) or None
            state["status"] = "paused" if reasons else "running"
            if all(job["status"] == "completed" for job in state["jobs"]):
                state.update(status="completed", completed_at=now())
                atomic(STATE_PATH, state)
                event("ALL_TRAINING_COMPLETE", count=len(state["jobs"]), evaluations_launched=False)
                return
            if not reasons and time.time()-last_gate >= 15:
                available = inventory()
                active = {job["gpu"] for job in active_jobs(state)}
                event("RESOURCE_CHECK", gpus=available, disk_free=free, active=sorted(active))
                for gpu in launch_gpus(state):
                    if not can_launch(state, gpu):
                        continue
                    if not state["pilot"].get("calibrated") and active:
                        break
                    pending = next((j for j in state["jobs"] if j["status"] == "pending"), None)
                    if pending is None:
                        break
                    if admit(available[gpu], free, required_memory(state)):
                        if launch(pending, gpu, state, processes, manifest):
                            active.add(gpu)
                        if state.get("fatal_pause") or any(job["status"] == "launching" for job in state["jobs"]):
                            break
                last_gate = time.time()
            estimate(state)
            state.pop("monitor_error", None)
        except Exception as exc:
            message = type(exc).__name__ + ": " + str(exc)
            if state.get("monitor_error") != message:
                deviation("Paused new launches after monitoring/validation error: " + message)
            state.update(monitor_error=message, status="paused", pause_reason=message)
            time.sleep(5)
        if time.time()-last_save >= 5:
            state["updated_at"] = now()
            atomic(STATE_PATH, state)
            last_save = time.time()
        time.sleep(2)


if __name__ == "__main__":
    main()
