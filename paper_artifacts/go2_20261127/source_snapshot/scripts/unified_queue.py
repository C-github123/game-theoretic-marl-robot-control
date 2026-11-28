"""Persistent seed-major training queue with immutable source provenance."""
import argparse
import collections
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

TREE = Path(os.environ.get("UNIFIED_QUEUE_SNAPSHOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(TREE / "scripts"))
sys.path.insert(0, str(TREE / "unified_retrain_src"))
from unified.config import METHODS, ROOT, RUNS
from unified.provenance import sha, source_manifest, write_json
from unified_jobs import runtime_environment

CST = datetime.timezone(datetime.timedelta(hours=8))


def now():
    return datetime.datetime.now(CST).isoformat(timespec="seconds")


def duplicate_checkpoints(jobs, job, digest):
    matches = []
    for other in jobs:
        if (other is job or other["status"] != "completed" or other["seed"] != job["seed"]
                or other["method"] == job["method"]):
            continue
        path = Path(other["run"]) / "model_3000.pt"
        if sha(path) == digest:
            matches.append(dict(method=other["method"], checkpoint=str(path), sha256=digest))
    return matches


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def gpu_info():
    fields = "index,uuid,memory.free,utilization.gpu"
    result = subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"], text=True)
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    occupied = {line.split(",")[0].strip() for line in processes.splitlines() if line.strip()}
    rows = {}
    for line in result.splitlines():
        index, uuid, free, utilization = [x.strip() for x in line.split(",")]
        rows[index] = dict(uuid=uuid, free_mib=int(free), utilization=int(utilization), occupied=uuid in occupied)
    return rows


def process_identity(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return dict(state=fields[0], start_ticks=fields[19])


class AdoptedProcess:
    """Monitor a preserved training process without claiming its OS exit code."""
    def __init__(self, pid, start_ticks):
        self.pid = pid
        self.start_ticks = start_ticks
        self.returncode = None

    def poll(self):
        identity = process_identity(self.pid)
        if identity is None or identity["start_ticks"] != self.start_ticks or identity["state"] == "Z":
            self.returncode = 0
        return self.returncode

    def wait(self, timeout=None):
        deadline = time.monotonic() + timeout if timeout is not None else float("inf")
        while self.poll() is None:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(.1)
        return self.returncode


def expand(args):
    control = args.control.resolve()
    config = json.loads((control / "queue.json").read_text())
    state = json.loads((control / "state.json").read_text())
    old_pid = state["supervisor_pid"]
    old_identity = process_identity(old_pid)
    if state["status"] != "running" or old_identity is None or old_identity["state"] in ("T", "Z"):
        raise SystemExit("A live, running supervisor is required")
    cmdline = (Path("/proc") / str(old_pid) / "cmdline").read_bytes().split(b"\0")
    if str(control).encode() not in cmdline or b"worker" not in cmdline:
        raise SystemExit("Supervisor process identity mismatch")
    gpus = args.gpus.split(",")
    shared = args.allow_shared_gpu.split(",")
    previous = state.get("resources", config)
    if (args.parallel != len(gpus) or len(set(gpus)) != len(gpus)
            or not set(previous["gpus"]) <= set(gpus) or not set(shared) <= set(gpus)
            or not set(previous["shared_gpus"]) <= set(shared)):
        raise SystemExit("Expansion must retain existing GPUs and sharing permissions")
    inventory = gpu_info()
    for gpu in set(gpus) - set(previous["gpus"]):
        info = inventory[gpu]
        if info["free_mib"] < 16000 or (info["occupied"] and gpu not in shared):
            raise SystemExit("New GPU unavailable: " + gpu)
    if (control / "GLOBAL_STOP_REQUEST.json").exists():
        raise SystemExit("An in-run check has requested a global stop")
    handoff = control / ("resource_change_" + datetime.datetime.now(CST).strftime("%Y%m%d_%H%M%S"))
    handoff.mkdir(exist_ok=False)
    script = handoff / "supervisor.py"
    shutil.copy2(Path(__file__).resolve(), script)
    child = None
    old_killed = False
    os.kill(old_pid, signal.SIGSTOP)
    try:
        deadline = time.monotonic() + 5
        while process_identity(old_pid)["state"] != "T":
            if time.monotonic() > deadline:
                raise RuntimeError("Supervisor did not pause")
            time.sleep(.05)
        state = json.loads((control / "state.json").read_text())
        assert state["supervisor_pid"] == old_pid and state["status"] == "running"
        adopted = {}
        for job in state["jobs"]:
            run = Path(job["run"])
            if job["status"] == "queued" and {p.name for p in run.iterdir()} != {"provenance.json"}:
                raise RuntimeError("Queue changed during handoff: " + str(run))
            if job["status"] != "running":
                continue
            identity = process_identity(job["pid"])
            if identity is None or identity["state"] in ("T", "Z"):
                raise RuntimeError("Running job cannot be adopted: " + str(run))
            command = (Path("/proc") / str(job["pid"]) / "cmdline").read_bytes().split(b"\0")
            assert str(run).encode() in command and str(Path(config["snapshot"]) / "scripts/unified_train.py").encode() in command
            adopted[str(job["pid"])] = identity
        request = dict(time=now(), old_supervisor_pid=old_pid, old_identity=old_identity,
                       previous_resources={key: previous[key] for key in ("gpus", "parallel", "shared_gpus")},
                       resources=dict(gpus=gpus, parallel=args.parallel, shared_gpus=shared),
                       gpu_inventory=inventory, adopted=adopted, state=state,
                       supervisor_script_sha256=sha(script), training_commit=config["commit_hash"],
                       training_code_hash=config["code_hash"], authorization="User: use GPU 6 together with GPU 1")
        write_json(handoff / "request.json", request)
        env = runtime_environment(gpus[0])
        env.update(UNIFIED_WORKSPACE_ROOT=config["workspace"], UNIFIED_QUEUE_SNAPSHOT=config["snapshot"])
        command = [sys.executable, "-B", str(script), "worker", "--control", str(control), "--handoff", str(handoff)]
        with (handoff / "supervisor.log").open("x") as log:
            child = subprocess.Popen(command, env=env, cwd=config["workspace"], stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 25
        while not (handoff / "READY.json").exists():
            if child.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Replacement supervisor did not become ready")
            time.sleep(.2)
        ready = json.loads((handoff / "READY.json").read_text())
        assert ready["pid"] == child.pid
        assert process_identity(old_pid)["start_ticks"] == old_identity["start_ticks"]
        # Stop only the paused scheduler. Training processes have their own sessions.
        os.kill(old_pid, signal.SIGKILL)
        old_killed = True
        write_json(handoff / "COMMIT.json", dict(time=now(), supervisor_pid=child.pid, training_pids_preserved=list(adopted)))
        atomic(control / "supervisor_current.json", dict(pid=child.pid, command=command, resources=request["resources"],
                                                        handoff=str(handoff), started_at=now()))
        print(json.dumps(dict(status="expanded", supervisor_pid=child.pid, handoff=str(handoff),
                              resources=request["resources"], preserved_training_pids=list(adopted)), indent=2), flush=True)
    except BaseException:
        if not old_killed:
            if child is not None and child.poll() is None:
                child.kill()
                child.wait()
            os.kill(old_pid, signal.SIGCONT)
        raise


def reference_data():
    root = ROOT / "paper_exports/go2_20260915/comparison/checkpoints"
    proposed = {}
    for seed in (1, 2, 3):
        path = root / ("ours_analytic_kl_s%d_3000" % seed) / "training_diagnostics.jsonl"
        rows = []
        with path.open() as stream:
            for line in stream:
                item = json.loads(line)
                if item["iteration"] <= 500:
                    rows.append({k: item[k] for k in ("iteration", "lr_after", "lr_before_min", "lr_before_mean", "lr_before_max", "reward")})
        assert [r["iteration"] for r in rows] == list(range(1, 501))
        proposed[str(seed)] = dict(source=str(path), source_sha256=sha(path), rows=rows)
    return dict(proposed=proposed, reward_units="last-100 completed episode joint return")


def prepare(args):
    gpus = args.gpus.split(",")
    shared = args.allow_shared_gpu.split(",") if args.allow_shared_gpu else []
    if args.parallel < 1 or args.parallel > len(set(gpus)) or len(gpus) != len(set(gpus)):
        raise SystemExit("Invalid parallelism/GPU list")
    if not set(shared) <= set(gpus):
        raise SystemExit("Shared GPU permission must be a subset of selected GPUs")
    if (RUNS / "_control/ACTIVE.json").exists() or (RUNS / "STATUS.md").exists():
        raise SystemExit("An existing formal queue must not be overwritten")
    for method in METHODS:
        if (RUNS / method).exists():
            raise SystemExit("Existing method directory: " + method)
    storage = args.data_root.resolve()
    if storage.exists():
        raise SystemExit("Storage destination must be new: " + str(storage))
    if shutil.disk_usage(storage.parent).free < 25*1024**3:
        raise SystemExit("At least 25 GiB free storage required before queue launch")
    inventory = gpu_info()
    for gpu in gpus:
        row = inventory[gpu]
        if row["free_mib"] < 16000 or (row["occupied"] and gpu not in shared):
            raise SystemExit("Selected GPU is unavailable: " + gpu)
    stamp = datetime.datetime.now(CST).strftime("%Y%m%d_%H%M%S")
    control = RUNS / "_control" / stamp
    snapshot = control / "snapshot"
    snapshot.mkdir(parents=True, exist_ok=False)
    manifest = source_manifest()
    for relative, digest in manifest["files"].items():
        source = TREE / relative
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        assert sha(destination) == digest
    write_json(snapshot / "SOURCE_MANIFEST.json", manifest)
    write_json(snapshot / "REFERENCE.json", reference_data())
    subprocess.run(["git", "init", "-q", str(snapshot)], check=True)
    subprocess.run(["git", "-C", str(snapshot), "add", "--all"], check=True)
    subprocess.run(["git", "-C", str(snapshot), "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false",
                    "-c", "user.name=Codex", "-c", "user.email=codex@localhost", "commit", "-q", "-m",
                    "Freeze unified 64-run training, provenance and in-run checks"], check=True)
    commit = subprocess.check_output(["git", "-C", str(snapshot), "rev-parse", "HEAD"], text=True).strip()
    storage.mkdir(exist_ok=False)
    for method in METHODS:
        (storage / method).mkdir()
        (RUNS / method).symlink_to(storage / method, target_is_directory=True)
    jobs = []
    for seed in range(1, 9):
        for method in METHODS:
            run = RUNS / method / ("seed_%d" % seed)
            run.mkdir(exist_ok=False)
            provenance = dict(commit_hash=commit, snapshot=str(snapshot), code_hash=manifest["code_hash"],
                              source_sha256_manifest=manifest["files"], method=method, seed=seed,
                              queue_index=len(jobs), created_at=now(), logical_run=str(run), physical_run=str(run.resolve()))
            write_json(run / "provenance.json", provenance)
            jobs.append(dict(method=method, seed=seed, run=str(run), status="queued", iteration=0, error=None))
    config = dict(created_at=now(), workspace=str(ROOT), storage=str(storage), snapshot=str(snapshot),
                  commit_hash=commit, code_hash=manifest["code_hash"], gpus=gpus, parallel=args.parallel,
                  shared_gpus=shared, initial_gpu_inventory=inventory, clip_limit=args.clip_limit,
                  reward_ratio_min=args.reward_ratio_min, jobs=jobs, queue_order="seed-major with seed barrier",
                  baseline_wall_hours_estimate=[80, 120], evaluation_enabled=False)
    write_json(control / "queue.json", config)
    write_json(RUNS / "_control/ACTIVE.json", dict(control=str(control), snapshot=str(snapshot), commit_hash=commit))
    env = runtime_environment(gpus[0])
    env["UNIFIED_WORKSPACE_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = str(snapshot / "unified_retrain_src") + ":/data/xiuze_xia/jingwen/isaacgym/isaacgym/python"
    command = [sys.executable, "-B", str(snapshot / "scripts/unified_queue.py"), "worker", "--control", str(control)]
    with (control / "supervisor.log").open("x") as log:
        child = subprocess.Popen(command, env=env, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write_json(control / "supervisor_pid.json", dict(pid=child.pid, command=command, started_at=now()))
    print(json.dumps(dict(supervisor_pid=child.pid, control=str(control), snapshot_commit=commit,
                          code_hash=manifest["code_hash"], gpus=gpus, parallel=args.parallel,
                          storage=str(storage), status_file=str(RUNS / "STATUS.md")), indent=2), flush=True)


def worker(control, handoff=None):
    config = json.loads((control / "queue.json").read_text())
    jobs = config["jobs"]
    running = {}
    state = dict(started_at=now(), supervisor_pid=os.getpid(), status="running", jobs=jobs, queue_message="")
    if handoff is not None:
        request = json.loads((handoff / "request.json").read_text())
        assert sha(Path(__file__)) == request["supervisor_script_sha256"]
        assert source_manifest()["code_hash"] == config["code_hash"] == request["training_code_hash"]
        config.update(request["resources"])
        state = request["state"]
        state.update(supervisor_pid=os.getpid(), resources=request["resources"], handoff=str(handoff))
        jobs = state["jobs"]
        for job in jobs:
            if job["status"] == "running":
                identity = request["adopted"][str(job["pid"])]
                process = AdoptedProcess(job["pid"], identity["start_ticks"])
                running[job["gpu"]] = (process, open(os.devnull, "w"), job)
                job["exit_code_source"] = "unavailable after scheduler adoption; completion marker and checkpoint hash required"
        write_json(handoff / "READY.json", dict(pid=os.getpid(), time=now()))
        deadline = time.monotonic() + 40
        while not (handoff / "COMMIT.json").exists():
            if time.monotonic() > deadline:
                raise RuntimeError("Handoff not committed; training processes left untouched")
            time.sleep(.1)
    stop_requested = [False]

    def signal_stop(signum, frame):
        stop_requested[0] = True
    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)

    def update_status(message=""):
        state.update(updated_at=now(), queue_message=message)
        atomic(control / "state.json", state)
        counts = dict(collections.Counter(job["status"] for job in jobs))
        lines = ["# Unified Retrain Status", "", "Updated: " + state["updated_at"], "",
                 "Queue: **%s**. %s" % (state["status"], message), "",
                 "Snapshot commit: `%s`" % config["commit_hash"],
                 "Source SHA256: `%s`" % config["code_hash"],
                 "GPUs: %s; parallel=%d; explicitly shared GPUs: %s." % (", ".join(config["gpus"]), config["parallel"], ", ".join(config["shared_gpus"])),
                 "Order: seed-major, finish each seed's batch before starting the next.",
                 "Initial wall-time planning estimate: %g-%g h at parallel=%d; shared-GPU speed may vary. No evaluation is scheduled."
                 % (80/config["parallel"], 120/config["parallel"], config["parallel"]),
                 "Counts: " + json.dumps(counts), "",
                 "| Method | " + " | ".join("Seed %d" % seed for seed in range(1, 9)) + " |",
                 "| --- | " + " | ".join(["---"]*8) + " |"]
        for method in METHODS:
            labels = []
            for job in (j for j in jobs if j["method"] == method):
                label = job["status"] + (" (%d)" % job["iteration"] if job["iteration"] else "")
                labels.append("[%s](%s/seed_%d/train.log)" % (label, method, job["seed"]))
            lines.append("| " + method + " | " + " | ".join(labels) + " |")
        lines.extend(["", "## In-run Checks", ""])
        for method, name in (("proposed_zero_sum", "lr_100"), ("proposed_zero_sum", "checkpoint_500"), ("one_sided", "one_sided_82")):
            path = RUNS / method / "seed_1/checks" / (name + ".json")
            status = json.loads(path.read_text())["status"] if path.exists() else "pending"
            lines.append("- %s: [%s](%s/seed_1/checks/%s.json)" % (name, status, method, name))
        if config.get("permanent_allocation_guards"):
            lines.append("- Every new run: startup coefficient assertion, per-iteration allocation guard after warm-up, and same-seed final checkpoint duplicate guard.")
            lines.append("- Proposed seed 1 retained under its original snapshot; see retention audit in the active control directory.")
        failures = [j for j in jobs if j.get("error")]
        if failures:
            lines.extend(["", "## Failures", ""])
            lines.extend("- %s seed %d: %s" % (j["method"], j["seed"], j["error"].replace("\n", " ")[:1200]) for j in failures)
        lines.extend(["", "A single-run process failure is recorded and the queue continues. An in-run check failure stops all runs.",
                      "Live controller log: `%s`." % str(((handoff or control) / "supervisor.log").relative_to(RUNS)), ""])
        temp = RUNS / "STATUS.md.tmp"
        temp.write_text("\n".join(lines))
        temp.replace(RUNS / "STATUS.md")

    def stop_all(reason):
        for gpu, (process, log, job) in running.items():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for gpu, (process, log, job) in running.items():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            log.close()
            job.update(status="stopped", error=reason, ended_at=now(), exit_code=process.returncode)
        running.clear()
        for job in jobs:
            if job["status"] == "queued":
                job["status"] = "not_started"
        state["status"] = "stopped"
        update_status(reason)

    update_status("Adopted existing training processes; expanding GPU capacity." if handoff else "Preparing the first full-size run; no smoke or evaluation runs.")
    try:
        while True:
            stop_file = control / "GLOBAL_STOP_REQUEST.json"
            if stop_requested[0] or stop_file.exists():
                stop_all(stop_file.read_text() if stop_file.exists() else "Supervisor interrupted")
                return
            for gpu, (process, log, job) in list(running.items()):
                run = Path(job["run"])
                progress = run / "progress.json"
                if progress.exists():
                    job["iteration"] = json.loads(progress.read_text())["iteration"]
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[gpu]
                marker = run / "RUN_COMPLETE.json"
                complete = json.loads(marker.read_text()) if marker.exists() else {}
                final_checkpoint = run / "model_3000.pt"
                valid = code == 0 and complete.get("iteration") == 3000 and final_checkpoint.is_file() and sha(final_checkpoint) == complete.get("checkpoint_sha256")
                observed_code = None if isinstance(process, AdoptedProcess) else code
                job.update(status="completed" if valid else "failed", ended_at=now(), exit_code=observed_code)
                if valid:
                    job["iteration"] = 3000
                    if config.get("permanent_allocation_guards"):
                        for name in ("allocation_82", "allocation_latest"):
                            check = run / "checks" / (name + ".json")
                            result = json.loads(check.read_text()) if check.exists() else {}
                            if result.get("status") != "PASS" or (name == "allocation_latest" and result.get("iteration") != 3000):
                                atomic(stop_file, dict(run=str(run), check=name, failures=["Required per-run allocation guard missing or failed"]))
                        matches = duplicate_checkpoints(jobs, job, complete["checkpoint_sha256"])
                        write_json(run / "checks/checkpoint_uniqueness.json",
                                   dict(status="FAIL" if matches else "PASS", seed=job["seed"],
                                        sha256=complete["checkpoint_sha256"], matches=matches, checked_at=now()))
                        if matches:
                            atomic(stop_file, dict(run=str(run), check="checkpoint_uniqueness",
                                                   failures=["Identical final checkpoint across methods for the same seed"], matches=matches))
                    required = {"proposed_zero_sum": ["lr_100", "checkpoint_500"], "one_sided": ["one_sided_82"]}.get(job["method"], []) if job["seed"] == 1 else []
                    for name in required:
                        check = run / "checks" / (name + ".json")
                        if not check.exists() or json.loads(check.read_text())["status"] != "PASS":
                            atomic(stop_file, dict(run=str(run), check=name, failures=["Required check missing or failed"]))
                else:
                    with (run / "train.log").open(errors="replace") as stream:
                        tail = "".join(collections.deque(stream, maxlen=20))
                    job["error"] = "Process exit %s; " % observed_code + tail[-2000:]
                    write_json(run / "FAILURE.json", dict(exit_code=observed_code, error=job["error"], time=now()))
                print("FINISH", job["method"], job["seed"], job["status"], flush=True)
            if stop_file.exists():
                continue
            pending = [j for j in jobs if j["status"] == "queued"]
            if not pending and not running:
                state["status"] = "completed" if all(j["status"] == "completed" for j in jobs) else "finished_with_failures"
                update_status("Training queue finished. Evaluation has not been started.")
                return
            message = ""
            if pending and len(running) < config["parallel"]:
                active_seed = min(j["seed"] for j in jobs if j["status"] in ("queued", "running"))
                eligible = [j for j in pending if j["seed"] == active_seed]
                inventory = gpu_info()
                for gpu in config["gpus"][:config["parallel"]]:
                    if gpu in running or not eligible:
                        continue
                    info = inventory[gpu]
                    if info["free_mib"] < 16000 or (info["occupied"] and gpu not in config["shared_gpus"]):
                        message = "Waiting for selected GPU capacity; other GPUs will not be used."
                        continue
                    if shutil.disk_usage(config["storage"]).free < 5*1024**3:
                        message = "Waiting for storage capacity; no files are deleted."
                        continue
                    if source_manifest()["code_hash"] != config["code_hash"]:
                        atomic(stop_file, dict(failures=["Immutable source snapshot hash mismatch"]))
                        break
                    job = eligible.pop(0)
                    run = Path(job["run"])
                    command = [sys.executable, "-B", str(TREE / "scripts/unified_train.py"), "--method", job["method"],
                               "--seed", str(job["seed"]), "--run-dir", str(run), "--iterations", "3000", "--num-envs", "4096",
                               "--expected-code-hash", config["code_hash"]]
                    env = runtime_environment(gpu)
                    env.update(UNIFIED_WORKSPACE_ROOT=str(ROOT), UNIFIED_QUEUE_CONTROL=str(control))
                    log = (run / "train.log").open("x")
                    try:
                        process = subprocess.Popen(command, env=env, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                                   stdin=subprocess.DEVNULL, start_new_session=True)
                    except OSError as exc:
                        log.close()
                        job.update(status="failed", error=repr(exc), ended_at=now())
                        write_json(run / "FAILURE.json", dict(error=repr(exc), time=now()))
                        continue
                    job.update(status="running", gpu=gpu, pid=process.pid, started_at=now())
                    write_json(run / "launch.json", dict(command=command, gpu=gpu, pid=process.pid, time=now()))
                    running[gpu] = (process, log, job)
                    print("START", job["method"], job["seed"], "GPU", gpu, "PID", process.pid, flush=True)
            update_status(message)
            time.sleep(5)
    except BaseException as exc:
        stop_all("Supervisor error: " + repr(exc))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    launch = sub.add_parser("launch")
    launch.add_argument("--gpus", required=True)
    launch.add_argument("--parallel", type=int, default=1)
    launch.add_argument("--allow-shared-gpu", default="")
    launch.add_argument("--data-root", type=Path, required=True)
    launch.add_argument("--clip-limit", type=float, default=.01)
    launch.add_argument("--reward-ratio-min", type=float, default=.5)
    daemon = sub.add_parser("worker")
    daemon.add_argument("--control", type=Path, required=True)
    daemon.add_argument("--handoff", type=Path)
    expansion = sub.add_parser("expand")
    expansion.add_argument("--control", type=Path, required=True)
    expansion.add_argument("--gpus", required=True)
    expansion.add_argument("--parallel", type=int, required=True)
    expansion.add_argument("--allow-shared-gpu", required=True)
    args = p.parse_args()
    if args.action == "launch":
        prepare(args)
    elif args.action == "expand":
        expand(args)
    else:
        worker(args.control, args.handoff)


if __name__ == "__main__":
    main()
