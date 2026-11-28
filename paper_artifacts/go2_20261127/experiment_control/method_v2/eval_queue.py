"""Stage-gated evaluation queue adapted from confirm_lowfric_v1/eval_queue.py."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from evaluate import CONTROL, ROOT, SNAPSHOT, STORAGE, CONDITIONS, sha, verify_source

PYTHON = Path("/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python")
GPUS = ("0", "1", "2", "5")
MAX_CONCURRENT_TASKS = 4
GIB = 1024 ** 3


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def event(kind, **values):
    record = dict(time=now(), kind=kind, **values)
    with (CONTROL / "eval_events.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def deviation(message):
    with (CONTROL / "DEVIATIONS.md").open("a") as stream:
        stream.write("\n- " + now() + ": Evaluation: " + message + "\n")
    event("DEVIATION", message=message)


def identity(pid):
    try:
        fields = Path("/proc/%d/stat" % pid).read_text().rsplit(") ", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def gpu_state():
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu",
                                      "--format=csv,noheader,nounits"], text=True, timeout=15)
    cards, uuid_index = {}, {}
    for row in csv.reader(output.splitlines()):
        index, uuid, free, util = [item.strip() for item in row]
        uuid_index[uuid] = index
        if index in GPUS:
            cards[index] = dict(uuid=uuid, free_mib=int(free), utilization=int(util), pids=[], own_pids=[])
    assert set(cards) == set(GPUS)
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                                      "--format=csv,noheader,nounits"], text=True, timeout=15)
    memory = {}
    for row in csv.reader(output.splitlines()):
        if len(row) != 3:
            continue
        uuid, pid, used = [item.strip() for item in row]
        if not pid.isdigit():
            continue
        pid, gpu = int(pid), uuid_index[uuid]
        if used.isdigit():
            memory[pid] = int(used)
        if gpu in cards:
            cards[gpu]["pids"].append(pid)
        try:
            command = Path("/proc/%d/cmdline" % pid).read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if str(CONTROL) in command or str(STORAGE) in command:
            assert gpu in GPUS, "method_v2 process on forbidden GPU: " + repr((gpu, pid))
            cards[gpu]["own_pids"].append(pid)
    return cards, memory


def environment(gpu, uuid):
    assert gpu in GPUS
    cache = STORAGE / "_cache/evaluation" / ("gpu_" + gpu)
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("UNIFIED_QUEUE_CONTROL", None)
    env.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID", UNIFIED_WORKSPACE_ROOT=str(ROOT),
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               PYTHONPATH=str(ROOT / "runs/unified_retrain/_analysis/dependency_overlay") + ":" +
                   str(SNAPSHOT / "unified_retrain_src") + ":/data/xiuze_xia/jingwen/isaacgym/isaacgym/python",
               LD_LIBRARY_PATH=str(PYTHON.parent.parent / "lib") + ":" + env.get("LD_LIBRARY_PATH", ""),
               TORCH_EXTENSIONS_DIR=str(cache / "torch_extensions"), CUDA_CACHE_PATH=str(cache / "cuda"),
               XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache / "matplotlib"), TMPDIR=str(cache / "tmp"),
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2", MAX_JOBS="2")
    return env


def can_launch(state, cards, gpu):
    if gpu not in GPUS:
        return False
    active = [job for job in state["jobs"] if job["status"] in ("running", "launching")]
    if any(job["gpu"] == gpu for job in active) or cards[gpu]["own_pids"]:
        return False
    # Include retained processes outside this queue, without counting a PID twice.
    pids = {pid for card in cards.values() for pid in card["own_pids"]}
    pids.update(job["pid"] for job in active if job.get("pid") is not None)
    reserved = sum(job.get("pid") is None for job in active)
    return len(pids) + reserved < MAX_CONCURRENT_TASKS


def check_registration(stage):
    implementation = read(CONTROL / "IMPLEMENTATION_MANIFEST.json")
    for name, expected in implementation["files"].items():
        assert sha(CONTROL / name) == expected, "Implementation changed: " + name
    name = "STAGE1_PLAN_v2" if stage == 1 else "STAGE2_PREREGISTRATION"
    path = CONTROL / (name + ".md")
    assert sha(path) == (CONTROL / (name + ".sha256")).read_text().split()[0]
    if stage == 2:
        assert path.stat().st_mode & 0o222 == 0
    return sha(path)


def prepare(stage, plan_path):
    registration = check_registration(stage)
    manifest = verify_source()
    plan = read(plan_path)
    expected_variants = ("P0_default", "V1_wide", "V2_wide_angvel", "V3_wide_angvel_kappa", "V4_wide_angvel_scale", "C0_cooperative")
    if stage == 1:
        expected = {(variant, seed) for variant in expected_variants for seed in range(101, 105)}
    else:
        selected = read(CONTROL / "stage1_selection.json")["selected_variant"]
        assert selected is not None
        expected = {(variant, seed) for variant in (selected, "C0_cooperative") for seed in range(201, 221)}
        expected.update(("P0_default", seed) for seed in range(201, 213))
    assert {(job["variant"], job["seed"]) for job in plan["jobs"]} == expected
    assert len(plan["jobs"]) == len(expected)
    jobs = []
    for item in plan["jobs"]:
        run = Path(item["run_dir"]).resolve()
        assert run == STORAGE / item["variant"] / ("seed_%d" % item["seed"])
        complete = read(run / "RUN_COMPLETE.json")
        assert complete["iteration"] == 3000
        assert complete["code_hash"] == "2faa248cac85c99cd1ad904def46088c5ac62194fe59548a413534e2b81cfcf2"
        assert complete["checkpoint_sha256"] == sha(run / "model_3000.pt")
        config = read(run / "unified_config.json")
        assert config["seed"] == item["seed"] and config["method"] == item["method"]
        for condition in CONDITIONS:
            jobs.append(dict(order=len(jobs) + 1, variant=item["variant"], method=item["method"], seed=item["seed"],
                             run_dir=str(run), condition=condition, scenario=condition,
                             output=str(run / "eval_method_v2" / condition), checkpoint_sha256=complete["checkpoint_sha256"]))
    value = dict(stage=stage, created_at=now(), jobs=jobs, count=len(jobs), all_training_completed=True,
                 training_plan_sha256=sha(plan_path), registration_sha256=registration,
                 evaluation_code_hash=manifest["code_hash"], wrapper_sha256=sha(CONTROL / "evaluate.py"))
    path = CONTROL / ("stage%d_eval_plan.json" % stage)
    if path.exists():
        saved = read(path)
        assert saved["jobs"] == jobs and saved["wrapper_sha256"] == value["wrapper_sha256"]
        return saved
    assert all(not Path(job["output"]).exists() for job in jobs)
    write_new(path, value)
    return value


def validate(job):
    output, run = Path(job["output"]), Path(job["run_dir"])
    validation = read(output / "validation.json")
    assert validation["status"] == "PASS"
    assert all(validation[key] is True for key in ("checkpoint_unchanged", "model_unchanged", "normalizers_restored_exactly", "normalizers_unchanged"))
    result = read(output / "scenario_result.json")
    assert (result["group"], result["training_seed"], result["scenario"]) == (job["method"], job["seed"], job["condition"])
    assert (result["num_envs"], result["eval_steps"], result["evaluation_seed"], result["checkpoint_iteration"]) == (512, 1500, 1, 3000)
    assert result["formal_run"] and result["normalizers_frozen"]
    manifest = read(SNAPSHOT / "SOURCE_MANIFEST.json")
    assert result["evaluation_code_hash"] == manifest["code_hash"]
    assert read(output / "source_manifest.json") == manifest
    complete = read(run / "RUN_COMPLETE.json")
    assert result["training_code_hash"] == complete["code_hash"]
    assert result["checkpoint_sha256"] == job["checkpoint_sha256"] == complete["checkpoint_sha256"] == sha(run / "model_3000.pt")
    norm = read(output / "normalizer_restore.json")
    assert norm["restored_matches_checkpoint"] and norm["unchanged_during_evaluation"]
    assert norm["environment_training"] is False and norm["restored"] == norm["after_evaluation"]
    assert norm["source"] == result["normalization_source"] == "checkpoint"
    assert all(norm["restored"][name]["initialized"] for name in ("prog_rms", "pose_rms"))
    cfg = read(output / "resolved_env.json")
    assert cfg["seed"] == 1 and cfg["env"]["num_envs"] == 512
    assert not cfg["domain_rand"]["randomize_friction"] and not cfg["domain_rand"]["push_robots"] and not cfg["noise"]["add_noise"]
    trained = read(run / "unified_config.json")["environment"]["rewards_mappo"]
    for key, value in trained.items():
        if key != "init_member_classes":
            assert cfg["rewards_mappo"][key] == value, key
    if job["condition"] == "low_friction":
        physics = read(output / "physics.json")
        assert validation["low_friction_checked"] and not physics["randomize_friction"]
        values = list(physics["ground"].values()) + [physics["robot_friction_min"], physics["robot_friction_max"]]
        assert physics["foot_shapes"]
        values += [row["friction"] for row in physics["foot_shapes"]]
        assert all(math.isclose(value, .30, abs_tol=1e-6) for value in values)
    provenance = read(output / "method_v2_evaluator.json")
    assert provenance["variant"] == job["variant"] and provenance["wrapper_sha256"] == sha(CONTROL / "evaluate.py")
    if job["condition"] == "push_x1.5":
        samples = provenance["push_samples"]
        assert [sample["step"] for sample in samples] == [100, 200, 700, 1400]
        for sample in samples:
            direction = -1 if (sample["step"] // 100) % 2 else 1
            expected = [1.8 * direction, -0.9 * direction]
            assert sample["requested"] == expected
            assert all(math.isclose(value, expected[index], abs_tol=1e-6) for name in ("after_write", "after_simulator_refresh")
                       for row in sample[name] for index, value in enumerate(row))
    assert result["episode_count"] > 0
    assert math.isclose(result["falls_per_100_episodes"], 100 * result["fall_event_count"] / result["episode_count"], abs_tol=1e-10)
    with (output / "per_episode_results.csv").open() as stream:
        assert sum(1 for _ in csv.DictReader(stream)) == result["episode_count"]
    return dict(variant=job["variant"], method=job["method"], seed=job["seed"], condition=job["condition"],
                status="PASS", output=str(output), result_sha256=sha(output / "scenario_result.json"))


def fail(job, state, code, reason=None):
    log = Path(job["output"]) / "eval.log"
    text = log.read_text(errors="replace")[-131072:].lower() if log.exists() else ""
    infrastructure = code in (-9, -15, -1) or any(token in text for token in (
        "cuda out of memory", "cudamalloc failed", "cannot allocate memory", "no space left on device",
        "disk quota exceeded", "driver shutting down", "gpu has fallen off", "cuda driver error"))
    if reason and reason.startswith("launch_oserror_"):
        infrastructure = reason.split(":", 1)[0] in ("launch_oserror_11", "launch_oserror_12", "launch_oserror_24", "launch_oserror_28", "launch_oserror_122")
    elif reason:
        infrastructure = False
    reason = reason or "exit_%s" % code
    job["failures"].append(dict(time=now(), reason=reason, infrastructure=infrastructure))
    deviation("%s seed %s %s attempt %s: %s" % (job["variant"], job["seed"], job["condition"], job["attempt"], reason))
    if infrastructure and job["attempt"] == 1:
        archive = Path(job["run_dir"]) / "eval_method_v2/_failed_attempts" / (job["condition"] + "_" + str(time.time_ns()))
        try:
            archive.parent.mkdir(parents=True, exist_ok=True)
            if Path(job["output"]).exists():
                Path(job["output"]).rename(archive)
        except OSError as exc:
            job["status"] = "failed"
            state["fatal_pause"] = "Failure archive unavailable; original output preserved: " + repr(exc)
            deviation(state["fatal_pause"])
            return
        job["failures"][-1]["archive"] = str(archive)
        job.update(status="pending", pid=None, gpu=None)
        deviation("Failed output preserved at %s; one fresh restart queued." % archive)
    else:
        job["status"] = "failed"
        state["fatal_pause"] = reason


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    lock = (CONTROL / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = prepare(args.stage, args.plan or CONTROL / ("run_plan.json" if args.stage == 1 else "stage2_run_plan.json"))
    if args.prepare_only:
        return
    path = CONTROL / ("stage%d_eval_state.json" % args.stage)
    state = read(path) if path.exists() else dict(stage=args.stage, status="running", peak_memory_mib=0, pilot=None,
        jobs=[dict(job, status="pending", attempt=0, failures=[], pid=None, gpu=None) for job in plan["jobs"]])
    processes = {}
    last_report = 0
    while not all(job["status"] == "completed" for job in state["jobs"]):
        try:
            cards, memory = gpu_state()
            for job in [item for item in state["jobs"] if item["status"] == "running"]:
                used = memory.get(job["pid"], 0)
                job["peak_memory_mib"] = max(job["peak_memory_mib"], used)
                state["peak_memory_mib"] = max(state["peak_memory_mib"], used)
                process = processes.get(job["order"])
                code = process.poll() if process else None
                if code is None and identity(job["pid"]) == job["process_identity"] and job["process_identity"] is not None:
                    continue
                job.update(returncode=code, finished_at=now(), elapsed_seconds=time.time() - job["started_epoch"])
                if code in (0, None) and (Path(job["output"]) / "method_v2_evaluator.json").exists():
                    try:
                        job["validation"] = validate(job)
                    except Exception as exc:
                        fail(job, state, code, "validation_error: " + repr(exc))
                    else:
                        job["status"] = "completed"
                        if state["pilot"] is None:
                            state["pilot"] = dict(seconds=job["elapsed_seconds"], peak_memory_mib=job["peak_memory_mib"])
                        event("EVAL_COMPLETE", stage=args.stage, order=job["order"], seconds=job["elapsed_seconds"])
                else:
                    fail(job, state, code)
            free = shutil.disk_usage("/data").free
            reasons = [state["fatal_pause"]] if state.get("fatal_pause") else []
            if free < 10 * GIB:
                reasons.append("/data below 10 GiB; own evaluation processes suspended")
                for job in state["jobs"]:
                    if job["status"] == "running" and not job.get("suspended") and identity(job["pid"]) == job["process_identity"]:
                        os.kill(job["pid"], signal.SIGSTOP)
                        job["suspended"] = True
                        deviation("Suspended own evaluation PID %s because /data < 10 GiB; explicit operator resume required." % job["pid"])
                state["fatal_pause"] = reasons[-1]
            if (CONTROL / "EVAL_PAUSE").exists():
                reasons.append("Operator EVAL_PAUSE")
            if any(job["status"] == "launching" for job in state["jobs"]):
                reasons.append("Interrupted launch requires reconciliation")
            state.update(status="paused" if reasons else "running", pause_reason="; ".join(reasons) or None)
            if not reasons:
                for gpu in GPUS:
                    active = [job for job in state["jobs"] if job["status"] in ("running", "launching")]
                    if not can_launch(state, cards, gpu):
                        continue
                    if state["pilot"] is None and active:
                        break
                    if cards[gpu]["free_mib"] <= max(6144, state["peak_memory_mib"] + 2048) or cards[gpu]["utilization"] >= 30:
                        continue
                    job = next((job for job in state["jobs"] if job["status"] == "pending"), None)
                    if job is None:
                        break
                    verify_source()
                    check_registration(args.stage)
                    output = Path(job["output"])
                    assert not output.exists(), str(output)
                    command = [str(PYTHON), "-B", str(CONTROL / "evaluate.py"), "--variant", job["variant"],
                        "--method", job["method"], "--seed", str(job["seed"]), "--run-dir", job["run_dir"], "--condition", job["condition"]]
                    job.update(status="launching", attempt=job["attempt"] + 1, command=command, gpu=gpu)
                    atomic(path, state)
                    try:
                        output.mkdir(parents=True)
                        with (output / "eval.log").open("x") as log:
                            process = subprocess.Popen(command, cwd=ROOT, env=environment(gpu, cards[gpu]["uuid"]),
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    except OSError as exc:
                        fail(job, state, None, "launch_oserror_%s: %s" % (exc.errno, exc))
                        atomic(path, state)
                        continue
                    processes[job["order"]] = process
                    job.update(status="running", pid=process.pid, process_identity=identity(process.pid),
                               started_epoch=time.time(), started_at=now(), peak_memory_mib=0)
                    atomic(path, state)
                    event("EVAL_START", stage=args.stage, order=job["order"], gpu=gpu, pid=process.pid)
            if time.time() - last_report >= 30:
                event("EVAL_STATUS", stage=args.stage, completed=sum(j["status"] == "completed" for j in state["jobs"]),
                      total=len(state["jobs"]), pause_reason=state["pause_reason"], disk_free_bytes=free)
                last_report = time.time()
        except Exception as exc:
            reason = repr(exc)
            if state.get("monitor_error") != reason:
                deviation("New evaluation launches paused: " + reason)
            state.update(status="paused", monitor_error=reason)
        state["updated_at"] = now()
        atomic(path, state)
        time.sleep(5)
    if state["status"] != "completed":
        state.update(status="completed", completed_at=now())
        atomic(path, state)
    validation_path = CONTROL / ("stage%d_EVALUATION_VALIDATION.json" % args.stage)
    value = dict(status="PASS", stage=args.stage, eval_state_sha256=sha(path), jobs=[validate(job) for job in state["jobs"]])
    if validation_path.exists():
        assert read(validation_path) == value
    else:
        write_new(validation_path, value)
    event("EVALUATION_VALIDATED", stage=args.stage, count=len(state["jobs"]), validation=str(validation_path))


if __name__ == "__main__":
    main()
