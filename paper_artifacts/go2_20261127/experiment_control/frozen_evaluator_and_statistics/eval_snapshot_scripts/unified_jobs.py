"""CPU-only job planning and bounded GPU subprocess scheduling."""
import argparse
import collections
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "unified_retrain_src"))
from unified.config import METHODS, RUNS, SCENARIOS
from unified.provenance import sha, source_manifest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "eval"))
    p.add_argument("--methods", "--method", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", "--seed", nargs="+", type=int, choices=range(1, 9), default=list(range(1, 9)))
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Separate _smoke run directories, 64 envs, 50 training iterations")
    p.add_argument("--config-check", action="store_true", help="Environment creation only; zero training iterations")
    p.add_argument("--check-batch", default="coefficient_fix")
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--command-protocol", choices=("v2", "v3"), default="v3")
    return p


def plan(args):
    root = RUNS / "_smoke" if args.smoke else RUNS
    iterations, num_envs = (50, 64) if args.smoke else (3000, 4096)
    if args.config_check:
        if args.action != "train" or args.smoke:
            raise ValueError("Config checks require train mode without --smoke")
        if Path(args.check_batch).name != args.check_batch:
            raise ValueError("check-batch must be a single directory name")
        root, iterations, num_envs = RUNS / "_config_checks" / args.check_batch, 0, 64
    jobs = []
    for seed in dict.fromkeys(args.seeds):
        for method in dict.fromkeys(args.methods):
            run = root / method / ("seed_%d" % seed)
            common = ["--method", method, "--seed", str(seed), "--run-dir", str(run)]
            if args.action == "train":
                jobs.append(dict(output=run, run=run, log="train.log", arguments=[str(ROOT / "scripts/unified_train.py"),
                                 *common, "--iterations", str(iterations), "--num-envs", str(num_envs)]))
                if args.config_check:
                    jobs[-1]["arguments"].append("--config-check")
            else:
                for scenario in dict.fromkeys(args.scenarios):
                    output = run / "eval" / scenario
                    jobs.append(dict(output=output, run=run, log="eval.log", arguments=[str(ROOT / "scripts/unified_eval.py"),
                                     *common, "--scenario", scenario, "--checkpoint-iteration", str(iterations),
                                     "--num-envs", "64" if args.smoke else "512", "--steps", "250" if args.smoke else "1500",
                                     "--command-protocol", args.command_protocol]))
    return jobs


def runtime_environment(gpu):
    env = os.environ.copy()
    python = Path(os.environ.get("UNIFIED_PYTHON", sys.executable))
    cache = RUNS / "_cache" / ("gpu_" + gpu.replace("/", "_"))
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               PYTHONPATH=str(ROOT / "unified_retrain_src") + ":/data/xiuze_xia/jingwen/isaacgym/isaacgym/python",
               LD_LIBRARY_PATH=str(python.parent.parent / "lib") + ":" + env.get("LD_LIBRARY_PATH", ""),
               TORCH_EXTENSIONS_DIR=str(cache / "torch_extensions"), CUDA_CACHE_PATH=str(cache / "cuda"),
               XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache / "matplotlib"),
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2", MAX_JOBS="2", PYTHONUNBUFFERED="1",
               TMPDIR=str(cache / "tmp"))
    return env


def main():
    args = parser().parse_args()
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if args.parallel < 1 or args.parallel > len(gpus) or len(set(gpus)) != len(gpus):
        raise SystemExit("--parallel must be positive and no larger than the number of distinct --gpus")
    jobs = plan(args)
    python = os.environ.get("UNIFIED_PYTHON", sys.executable)
    if args.dry_run:
        for i, job in enumerate(jobs):
            print("CUDA_VISIBLE_DEVICES=" + shlex.quote(gpus[i % args.parallel]) + " " +
                  shlex.join([python, "-B", *job["arguments"]]) + " > " + shlex.quote(str(job["output"] / job["log"])) + " 2>&1")
        print("# %d jobs; max concurrent=%d; no directories created or processes launched" % (len(jobs), args.parallel))
        return
    active_queue = RUNS / "_control/ACTIVE.json"
    if args.action == "eval" and not args.smoke and active_queue.exists():
        control = Path(json.loads(active_queue.read_text())["control"])
        state_path = control / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if len(state.get("jobs", [])) != 64 or not all(job["status"] == "completed" for job in state["jobs"]):
            raise SystemExit("Full evaluation is blocked until all 64 training runs complete")
    for job in jobs:
        if job["output"].exists():
            raise SystemExit("Refusing to overwrite existing directory: " + str(job["output"]))
        if args.action == "eval":
            marker = job["run"] / "RUN_COMPLETE.json"
            if not marker.exists():
                raise SystemExit("Training incomplete: " + str(marker))
            done = json.loads(marker.read_text())
            expected = 50 if args.smoke else 3000
            checkpoint = job["run"] / ("model_%d.pt" % expected)
            if done["iteration"] != expected or not checkpoint.exists() or done["checkpoint_sha256"] != sha(checkpoint):
                raise SystemExit("Final checkpoint verification failed: " + str(checkpoint))
    manifest = source_manifest()
    pending = collections.deque(jobs)
    available = collections.deque(gpus[:args.parallel])
    running = []
    failures = []
    try:
        while pending or running:
            while pending and available and not failures:
                job = pending.popleft()
                gpu = available.popleft()
                job["output"].mkdir(parents=True, exist_ok=False)
                log = (job["output"] / job["log"]).open("x")
                command = [python, "-B", *job["arguments"], "--expected-code-hash", manifest["code_hash"]]
                try:
                    process = subprocess.Popen(command, cwd=str(ROOT), env=runtime_environment(gpu), stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                except BaseException:
                    log.close()
                    raise
                running.append((process, log, gpu, job))
                print("START", process.pid, "GPU", gpu, job["output"], flush=True)
            for item in running[:]:
                process, log, gpu, job = item
                code = process.poll()
                if code is None:
                    continue
                log.close()
                running.remove(item)
                available.append(gpu)
                print("EXIT", code, job["output"], flush=True)
                if code:
                    failures.append(str(job["output"]))
            if failures and not running:
                break
            if running:
                time.sleep(.5)
    except BaseException:
        for process, log, _, _ in running:
            os.killpg(process.pid, signal.SIGTERM)
        for process, log, _, _ in running:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            log.close()
        raise
    if failures:
        raise SystemExit("Failed; remaining jobs were not launched: " + ", ".join(failures))


if __name__ == "__main__":
    main()
