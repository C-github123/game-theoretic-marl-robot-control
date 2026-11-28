"""Audit, freeze, preflight, and resume the coefficient-corrected formal queue."""
import argparse
import copy
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

TREE = Path(os.environ.get("UNIFIED_RESUME_SNAPSHOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(TREE / "scripts"))
sys.path.insert(0, str(TREE / "unified_retrain_src"))
from unified.config import COEFFICIENTS, METHODS, ROOT, RUNS
from unified.provenance import sha, source_manifest, write_json
from unified_jobs import runtime_environment
from unified_queue import atomic, gpu_info, now, process_identity, reference_data

INVALID_METHODS = ("cooperative", "same_sign", "reversed", "one_sided")
EXPECTED_SNAPSHOT = "c09a9b473d669b6109c4de14283b01e0169262c4"


def file_manifest(directory):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def archive_invalid(args):
    """Archive files only. This action never constructs an environment or process."""
    control = args.control.resolve()
    prepared = json.loads((control / "prepared.json").read_text())
    old_control = Path(prepared["old_control"])
    state = json.loads((old_control / "state.json").read_text())
    assert state["status"] == "stopped" and process_identity(state["supervisor_pid"]) is None
    config = json.loads((old_control / "queue.json").read_text())
    archive = Path(config["storage"]) / "_invalid_coeff_override"
    logical = RUNS / "_invalid_coeff_override"
    record = control / "manual_archive.json"
    if record.exists():
        validate_archive(control)
        print("Archive already complete and hashes verified; nothing changed.")
        return
    assert not (control / "queue.json").exists(), "Corrected queue already prepared"
    assert not archive.exists() and not logical.exists()
    moves = []
    for method in INVALID_METHODS:
        source = (RUNS / method / "seed_1").resolve()
        assert source.is_dir()
        moves.append(dict(method=method, source=str(source), destination=str(archive / method / "seed_1"),
                          files=file_manifest(source)))
    write_json(control / "manual_archive_plan.json", dict(time=now(), moves=moves))
    archive.mkdir(exist_ok=False)
    logical.symlink_to(archive, target_is_directory=True)
    for row in moves:
        destination = Path(row["destination"])
        destination.parent.mkdir(exist_ok=False)
        Path(row["source"]).rename(destination)
        assert file_manifest(destination) == row["files"]
    with (archive / "README.md").open("x") as stream:
        stream.write(
            "# Invalid Coefficient Override Runs\n\n"
            "Archived on 2026-11-14 at the user's request. No files were deleted.\n\n"
            "Cooperative, Same-sign, Reversed and One-sided seed 1 were all run\n"
            "with actual stance/swing coefficients (1,-1): default CLI parsing\n"
            "overwrote the intended per-method values (0,0), (1,1), (-1,1), (2,0).\n"
            "Their directory labels therefore do not identify valid runs of those\n"
            "methods. Cooperative and Same-sign finished 3000 iterations; Reversed\n"
            "and One-sided stopped after the One-sided iteration-82 guard failed.\n\n"
            "All original logs, checkpoints and provenance are preserved verbatim.\n"
            "These runs are excluded from the corrected 63-run queue. Proposed\n"
            "seed 1 remains in its original directory under its original snapshot.\n\n"
            "The archive is physically stored on the same /data1 filesystem, with\n"
            "runs/unified_retrain/_invalid_coeff_override pointing here. File hashes\n"
            "and exact source/destination paths are recorded in\n"
            "runs/unified_retrain/_control/20261113_coefficient_fix/manual_archive.json.\n"
            "Archival did not launch training, simulation, evaluation or a scheduler.\n")
    write_json(record, dict(status="PASS", time=now(), archive=str(archive), logical_archive=str(logical),
                            moves=moves, files_verified=sum(len(row["files"]) for row in moves)))
    print(json.dumps(dict(status="archived", archive=str(logical), methods=list(INVALID_METHODS),
                          files_verified=sum(len(row["files"]) for row in moves), training_launched=False), indent=2))


def validate_archive(control):
    record = json.loads((control / "manual_archive.json").read_text())
    assert Path(record["logical_archive"]).resolve() == Path(record["archive"])
    assert {row["method"] for row in record["moves"]} == set(INVALID_METHODS)
    for row in record["moves"]:
        assert not Path(row["source"]).exists(), row["source"]
        assert file_manifest(Path(row["destination"])) == row["files"], row["destination"]
    return record


def free_gpu_indices(inventory):
    # Occupied GPU contexts remain ineligible even at 0% utilization.
    return [gpu for gpu, info in inventory.items() if not info["occupied"]
            and info["free_mib"] >= 16000 and info.get("used_mib", float("inf")) <= 1024
            and info["utilization"] <= 10]


def resource_inventory():
    inventory = gpu_info()
    memory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
                                      "--format=csv,noheader,nounits"], text=True)
    for line in memory.splitlines():
        index, used = line.split(",")
        inventory[index.strip()]["used_mib"] = int(used.strip())
    return inventory


def select_resources(args):
    if args.gpus == "auto":
        assert args.parallel >= 1
        assert not args.allow_shared_gpu, "Auto mode selects completely unoccupied GPUs only"
        while True:
            inventory = resource_inventory()
            free = free_gpu_indices(inventory)
            if len(free) >= args.parallel:
                return free[:args.parallel], [], inventory
            if not args.wait_for_free_gpus:
                raise SystemExit("Not enough fully unoccupied GPUs: " + repr(free))
            print(now(), "Waiting for %d fully unoccupied GPU(s); currently %s" % (args.parallel, free), flush=True)
            time.sleep(30)
    gpus = args.gpus.split(",")
    shared = args.allow_shared_gpu.split(",") if args.allow_shared_gpu else []
    assert 1 <= args.parallel <= len(set(gpus)) == len(gpus) and set(shared) <= set(gpus)
    inventory = resource_inventory()
    for gpu in gpus:
        info = inventory[gpu]
        assert info["free_mib"] >= 16000 and (not info["occupied"] or gpu in shared), (gpu, info)
    return gpus, shared, inventory

def august_audit():
    root = ROOT / "github_release/game-theoretic-marl-robot-control/runs/reward_allocation_full_20260827_211633/runs"
    mapping = dict(proposed_zero_sum="proposed_zero_sum", cooperative="cooperative", same_sign="same_sign",
                   reversed="reversed_zero_sum", one_sided="one_sided", asymmetric="asymmetric_non_zero_sum")
    rows = []
    for seed in range(1, 6):
        digests = set()
        for method, archived in mapping.items():
            run = root / archived / ("seed_%d" % seed)
            config = json.loads((run / "resolved_config.json").read_text())
            rewards = config["environment_config"]["rewards_mappo"]
            actual = [rewards[k] for k in ("q_stance_coef", "q_swing_coef")]
            assert actual == list(COEFFICIENTS[method]), (run, actual)
            assert [config[k] for k in ("q_stance_coef", "q_swing_coef")] == actual
            command = (run / "command.sh").read_text()
            assert "--q-stance-coef=" in command and "--q-swing-coef=" in command
            checkpoint = run / "model_3000.pt"
            digest = sha(checkpoint)
            assert digest not in digests, (seed, method, digest)
            digests.add(digest)
            rows.append(dict(method=method, archived_method=archived, seed=seed, actual=actual,
                             expected=list(COEFFICIENTS[method]), checkpoint=str(checkpoint), sha256=digest,
                             resolved_config=str(run / "resolved_config.json"), config_sha256=sha(run / "resolved_config.json"),
                             explicit_cli_coefficients=True))
    return dict(status="PASS", run_count=len(rows), distinct_hashes_per_seed=6, rows=rows)


def prepare(args):
    control = args.control.resolve()
    control.mkdir(parents=True, exist_ok=False)
    active = json.loads((RUNS / "_control/ACTIVE.json").read_text())
    old_control = Path(active["control"])
    old_state = json.loads((old_control / "state.json").read_text())
    assert old_state["status"] == "stopped"
    assert process_identity(old_state["supervisor_pid"]) is None
    old_snapshot = Path(active["snapshot"])
    old_manifest = json.loads((old_snapshot / "SOURCE_MANIFEST.json").read_text())
    manifest = source_manifest()
    diffs = []
    changed = []
    for relative, digest in old_manifest["files"].items():
        assert sha(old_snapshot / relative) == digest
        if manifest["files"].get(relative) != digest:
            changed.append(relative)
            diffs.extend(difflib.unified_diff((old_snapshot / relative).read_text().splitlines(True),
                                            (TREE / relative).read_text().splitlines(True),
                                            fromfile="old/"+relative, tofile="new/"+relative))
    allowed = {"unified_retrain_src/unified/config.py", "unified_retrain_src/unified/runtime.py",
               "scripts/unified_train.py", "scripts/unified_jobs.py", "scripts/unified_queue.py"}
    assert set(changed) <= allowed, changed
    old_runtime = (old_snapshot / "unified_retrain_src/unified/runtime.py").read_text()
    new_runtime = (TREE / "unified_retrain_src/unified/runtime.py").read_text()
    assert new_runtime.replace("overlay, preserve_reward_coefficients", "overlay").replace(
        "    preserve_reward_coefficients(args, env_cfg.rewards_mappo)\n", "") == old_runtime
    old_config = (old_snapshot / "unified_retrain_src/unified/config.py").read_text()
    assert (TREE / "unified_retrain_src/unified/config.py").read_text().split("\n\ndef preserve_reward_coefficients")[0].rstrip() == old_config.rstrip()
    (control / "source_changes.diff").write_text("".join(diffs))
    write_json(control / "august_audit.json", august_audit())
    proposed = RUNS / "proposed_zero_sum/seed_1"
    complete = json.loads((proposed / "RUN_COMPLETE.json").read_text())
    assert complete["checkpoint_sha256"] == sha(proposed / "model_3000.pt")
    resolved = json.loads((proposed / "resolved_config.json").read_text())
    assert (resolved["q_stance_coef"], resolved["q_swing_coef"]) == (1., -1.)
    for name in ("lr_100", "checkpoint_500"):
        assert json.loads((proposed / "checks" / (name+".json")).read_text())["status"] == "PASS"
    retention = dict(status="PASS", old_snapshot_commit=active["commit_hash"], old_code_hash=old_manifest["code_hash"],
                     old_snapshot=str(old_snapshot), checkpoint_sha256=complete["checkpoint_sha256"],
                     changed_files=changed, unchanged_training_core_files=len(old_manifest["files"])-len(changed),
                     reason="The fix only supplies CLI coefficients for non-default pairs. Proposed (1,-1) does not execute that mutation branch. Core environment, reward, policy, optimizer, runner and KL controller are byte-identical; new guards only observe.")
    write_json(control / "retained_proposed.json", retention)
    snapshot = control / "snapshot"
    snapshot.mkdir()
    for relative, digest in manifest["files"].items():
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(TREE / relative, destination)
        assert sha(destination) == digest
    write_json(snapshot / "SOURCE_MANIFEST.json", manifest)
    write_json(snapshot / "REFERENCE.json", reference_data())
    subprocess.run(["git", "init", "-q", str(snapshot)], check=True)
    subprocess.run(["git", "-C", str(snapshot), "add", "--all"], check=True)
    subprocess.run(["git", "-C", str(snapshot), "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false",
                    "-c", "user.name=Codex", "-c", "user.email=codex@localhost", "commit", "-q", "-m",
                    "Preserve method coefficients and guard every unified training run"], check=True)
    commit = subprocess.check_output(["git", "-C", str(snapshot), "rev-parse", "HEAD"], text=True).strip()
    write_json(control / "prepared.json", dict(snapshot=str(snapshot), commit_hash=commit, code_hash=manifest["code_hash"],
                                               old_control=str(old_control), old_active=active, created_at=now()))
    print(json.dumps(dict(control=str(control), snapshot=str(snapshot), commit_hash=commit, code_hash=manifest["code_hash"]), indent=2))


def launch(args):
    control = args.control.resolve()
    prepared = json.loads((control / "prepared.json").read_text())
    snapshot = Path(prepared["snapshot"])
    manifest = json.loads((snapshot / "SOURCE_MANIFEST.json").read_text())
    assert TREE == snapshot and source_manifest() == manifest
    assert prepared["commit_hash"] == EXPECTED_SNAPSHOT
    assert subprocess.check_output(["git", "-C", str(snapshot), "rev-parse", "HEAD"], text=True).strip() == EXPECTED_SNAPSHOT
    if (control / "queue.json").exists():
        raise SystemExit("This corrected queue has already been prepared for launch")
    preflight = RUNS / "_config_checks" / args.check_batch
    checks = []
    for method in METHODS:
        path = preflight / method / "seed_1/CONFIG_CHECK_COMPLETE.json"
        result = json.loads(path.read_text())
        assert result["status"] == "PASS" and result["code_hash"] == prepared["code_hash"]
        assert result["training_iterations"] == 0 and not result["runner_created"]
        checks.append(dict(path=str(path), **result))
    old_control = Path(prepared["old_control"])
    old_config = json.loads((old_control / "queue.json").read_text())
    old_state = json.loads((old_control / "state.json").read_text())
    assert old_state["status"] == "stopped" and process_identity(old_state["supervisor_pid"]) is None
    prearchived = validate_archive(control) if (control / "manual_archive.json").exists() else None
    gpus, shared, inventory = select_resources(args)
    storage = Path(old_config["storage"])
    assert shutil.disk_usage(storage).free > 10*1024**3
    write_json(control / "preflight.json", dict(status="PASS", checks=checks))
    archive = storage / "_invalid_coeff_override"
    if prearchived is None:
        archive.mkdir(exist_ok=False)
        (RUNS / "_invalid_coeff_override").symlink_to(archive, target_is_directory=True)
        (archive / "README.md").write_text(
        "# Invalid Coefficient Override Runs\n\n"
        "Preserved on 2026-11-13. Cooperative, Same-sign, Reversed and One-sided seed 1\n"
        "were all run with effective coefficients (1,-1), because default CLI parsing\n"
        "overwrote the intended method configuration. They are invalid as those methods.\n"
        "No checkpoints or logs were deleted. The first two completed; the latter two\n"
        "were stopped by the One-sided iteration-82 guard. Original provenance remains\n"
        "inside each directory. They are excluded from the corrected training queue.\n")
    reservations = storage / "_reservations_before_coefficient_fix"
    reservations.mkdir(exist_ok=False)
    jobs = []
    moves = []
    for old in old_state["jobs"]:
        method, seed = old["method"], old["seed"]
        run = Path(old["run"])
        if method == "proposed_zero_sum" and seed == 1:
            job = copy.deepcopy(old)
            job["retained_original_snapshot"] = True
            provenance = json.loads((run / "provenance.json").read_text())
            write_json(control / "retained_provenance_before.json", provenance)
            provenance["retained_original_snapshot"] = json.loads((control / "retained_proposed.json").read_text())
            provenance["actual_reward_allocation_after_env_creation"] = dict(status="PASS", configured_coefficients=[1., -1.],
                  effective_q_coefficients=[1., -1.], evidence="Original resolved_config.json and runtime checkpoint_500 guard")
            atomic(run / "provenance.json", provenance)
            jobs.append(job)
            continue
        invalid = seed == 1 and method in INVALID_METHODS
        destination = (archive if invalid else reservations) / method / ("seed_%d" % seed)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not invalid:
            assert {p.name for p in run.iterdir()} == {"provenance.json"}
        source = run.resolve()
        if not (invalid and prearchived is not None):
            source.rename(destination)
        moves.append(dict(source=str(source), destination=str(destination), invalid=invalid,
                          previously_archived=invalid and prearchived is not None))
        run.mkdir(exist_ok=False)
        write_json(run / "provenance.json", dict(commit_hash=prepared["commit_hash"], snapshot=str(snapshot),
                   code_hash=manifest["code_hash"], source_sha256_manifest=manifest["files"], method=method, seed=seed,
                   queue_index=len(jobs), created_at=now(), logical_run=str(run), physical_run=str(run.resolve())))
        jobs.append(dict(method=method, seed=seed, run=str(run), status="queued", iteration=0, error=None))
    write_json(control / "archive_moves.json", moves)
    config = dict(old_config, created_at=now(), snapshot=str(snapshot), commit_hash=prepared["commit_hash"],
                  code_hash=manifest["code_hash"], gpus=gpus, parallel=args.parallel, shared_gpus=shared,
                  initial_gpu_inventory=inventory, jobs=jobs, permanent_allocation_guards=True,
                  resumed_from=str(old_control), retained_completed_runs=1, evaluation_enabled=False)
    write_json(control / "queue.json", config)
    write_json(control / "manual_launcher_provenance.json", dict(script=str(Path(__file__).resolve()),
               sha256=sha(Path(__file__)), training_snapshot=str(snapshot), commit_hash=EXPECTED_SNAPSHOT,
               resources=dict(gpus=gpus, parallel=args.parallel, shared_gpus=shared), time=now()))
    shutil.copy2(RUNS / "STATUS.md", control / "STATUS_BEFORE_RESUME.md")
    write_json(control / "ACTIVE_BEFORE_RESUME.json", json.loads((RUNS / "_control/ACTIVE.json").read_text()))
    atomic(RUNS / "_control/ACTIVE.json", dict(control=str(control), snapshot=str(snapshot), commit_hash=prepared["commit_hash"]))
    env = runtime_environment(gpus[0])
    env.update(UNIFIED_WORKSPACE_ROOT=str(ROOT), UNIFIED_QUEUE_SNAPSHOT=str(snapshot))
    command = [sys.executable, "-B", str(snapshot / "scripts/unified_queue.py"), "worker", "--control", str(control)]
    with (control / "supervisor.log").open("x") as log:
        process = subprocess.Popen(command, env=env, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    write_json(control / "supervisor_pid.json", dict(pid=process.pid, command=command, started_at=now()))
    print(json.dumps(dict(status="resumed", supervisor_pid=process.pid, gpus=gpus, parallel=args.parallel,
                         retained=1, queued=63, control=str(control)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "launch", "archive-only"))
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--check-batch", default="coefficient_fix_20261113")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--allow-shared-gpu", default="")
    parser.add_argument("--wait-for-free-gpus", action="store_true")
    args = parser.parse_args()
    if args.action == "archive-only":
        archive_invalid(args)
    elif args.action == "prepare":
        prepare(args)
    else:
        launch(args)
