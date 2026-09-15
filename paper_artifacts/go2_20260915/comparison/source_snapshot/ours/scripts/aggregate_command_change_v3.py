#!/usr/bin/env python3
"""Prepare, validate, and aggregate the formal command-change-v3 evaluations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from legged_gym.scripts.command_schedule_v3 import (  # noqa: E402
    EXPECTED_ENV_SWITCH_EVENT_COUNT,
    EXPECTED_GLOBAL_SWITCH_COUNT,
    FORMAL_EPISODE_CAP_STEPS,
    FORMAL_EVAL_STEPS,
    FORMAL_NUM_ENVS,
    PROTOCOL_VERSION,
    SEQUENCE_FIELDS,
    EpisodeEventTrackerV3,
    SwitchEventTracker,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    load_command_sequence,
    sha256_file,
    write_command_sequence,
)
from legged_gym.scripts.eval_metrics_v2 import GROUP_COEFFICIENTS, TRAINING_SEEDS  # noqa: E402


DEFAULT_RUN_ROOT = REPO_ROOT / "runs" / "reward_allocation_full_20260827_211633"
RESULT_FIELDS = (
    "protocol_version", "group", "training_seed", "evaluation_seed", "scenario",
    "checkpoint_path", "checkpoint_sha256", "command_sequence_sha256",
    "checkpoint_iteration", "num_envs", "eval_steps", "policy_dt_seconds",
    "duration_seconds", "episode_cap_steps", "episode_cap_seconds",
    "switch_interval_steps", "post_switch_window_steps", "settling_error_threshold",
    "settling_stable_steps", "q_stance_coef", "q_swing_coef", "allocation_sum",
    "allocation_gap", "abs_allocation_strength", "velocity_tracking_error",
    "foot_slip", "pitch_rms", "yaw_tracking_error", "raw_q_mean",
    "raw_q_abs_mean", "clipped_q_mean", "clipped_q_abs_mean", "q_clip_fraction",
    "stance_q_contribution_mean", "swing_q_contribution_mean",
    "allocated_q_sum_mean", "allocated_q_sum_abs_mean", "allocated_q_l1_mean",
    "stance_reward", "swing_reward", "joint_reward",
    "initial_reset_suppressed_count", "valid_episode_count", "episode_count",
    "fall_event_count", "time_limit_event_count", "censored_episode_count",
    "falls_per_100_episodes", "survival_rate_at_1500", "first_fall_time_steps",
    "first_fall_observed", "mean_episode_length", "first_fall_time_seconds",
    "scheduled_global_switch_count", "scheduled_env_switch_event_count",
    "command_switch_count", "eligible_switch_event_count", "excluded_switch_event_count",
    "settling_success_count", "settling_censored_count", "settling_excluded_count",
    "post_switch_valid_event_count", "post_switch_tracking_error",
    "post_switch_peak_error", "settling_time", "settling_time_success_median_seconds",
    "initialization_transition_excluded", "physical_gpu_index", "physical_gpu_uuid",
    "cuda_visible_devices", "process_local_cuda_index", "process_pid",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--validate-task-output", action="store_true")
    mode.add_argument("--validate-task", action="store_true")
    parser.add_argument("--task-group", choices=tuple(GROUP_COEFFICIENTS))
    parser.add_argument("--task-seed", type=int, choices=TRAINING_SEEDS)
    return parser.parse_args()


def resolve_roots(args: argparse.Namespace) -> Tuple[Path, Path]:
    run_root = args.run_root.expanduser().resolve()
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root else run_root / "evaluation_command_v3"
    )
    if "evaluation_command_v3" not in output_root.parts:
        raise ValueError("output root must be an isolated evaluation_command_v3 path")
    output_root.mkdir(parents=True, exist_ok=True)
    return run_root, output_root


def task_directory(output_root: Path, group: str, seed: int) -> Path:
    return output_root / "runs" / group / f"seed_{seed}" / "command_change"


def reject_nonfinite(value: object, context: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            reject_nonfinite(child, f"{context}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_nonfinite(child, f"{context}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{context} contains NaN/Inf")


def read_json(path: Path) -> Dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain an object")
    reject_nonfinite(value, str(path))
    return value


def training_ranges(run_root: Path) -> Dict[str, Sequence[float]]:
    ranges = None
    for group in GROUP_COEFFICIENTS:
        for seed in TRAINING_SEEDS:
            path = run_root / "runs" / group / f"seed_{seed}" / "resolved_config.yaml"
            value = yaml.safe_load(path.read_text(encoding="utf-8"))
            current = value["environment_config"]["commands"]["ranges"]
            selected = {
                name: [float(item) for item in current[name]]
                for name in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
            }
            if ranges is None:
                ranges = selected
            elif selected != ranges:
                raise ValueError(f"training command ranges differ in {path}")
    if ranges is None:
        raise ValueError("no resolved training configs")
    return ranges


def expected_checkpoint(run_root: Path, group: str, seed: int) -> Path:
    return run_root / "runs" / group / f"seed_{seed}" / "model_3000.pt"


def checkpoint_iteration(path: Path) -> int:
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a checkpoint mapping")
    return int(value.get("iter", -1))


def prepare_checkpoints(run_root: Path, output_root: Path) -> Dict[Tuple[str, int], Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    lookup: Dict[Tuple[str, int], Dict[str, object]] = {}
    v2_manifest_path = run_root / "evaluation_v2" / "checkpoint_manifest.tsv"
    with v2_manifest_path.open(newline="", encoding="utf-8") as stream:
        v2_rows = {
            (row["group"], int(row["training_seed"])): row
            for row in csv.DictReader(stream, delimiter="\t")
        }
    for group in GROUP_COEFFICIENTS:
        for seed in TRAINING_SEEDS:
            path = expected_checkpoint(run_root, group, seed).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            iteration = checkpoint_iteration(path)
            digest = sha256_file(path)
            if iteration != 3000:
                raise ValueError(f"{path} contains iter={iteration}, expected 3000")
            v2 = v2_rows.get((group, seed))
            if v2 is None or v2["checkpoint_sha256"] != digest:
                raise ValueError(f"final checkpoint hash disagrees with v2 for {group}/seed_{seed}")
            recorded = path.parent / "final_checkpoint_sha256.txt"
            if recorded.is_file() and recorded.read_text(encoding="utf-8").split()[0] != digest:
                raise ValueError(f"recorded final checkpoint hash mismatch for {path}")
            row = {
                "group": group,
                "training_seed": seed,
                "checkpoint_iteration": iteration,
                "checkpoint_path": str(path),
                "checkpoint_sha256": digest,
                "size_bytes": path.stat().st_size,
            }
            rows.append(row)
            lookup[(group, seed)] = row
    if len(rows) != 30:
        raise AssertionError("expected 30 final checkpoints")
    atomic_write_csv(
        output_root / "checkpoint_manifest.tsv",
        ("group", "training_seed", "checkpoint_iteration", "checkpoint_path", "checkpoint_sha256", "size_bytes"),
        rows,
        delimiter="\t",
    )
    return lookup


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def storage_estimate(run_root: Path, output_root: Path) -> Dict[str, object]:
    sizes = [
        directory_size(run_root / "evaluation_v2" / "runs" / group / f"seed_{seed}" / "command_change")
        for group in GROUP_COEFFICIENTS
        for seed in TRAINING_SEEDS
    ]
    if len(sizes) != 30 or any(value <= 0 for value in sizes):
        raise ValueError("cannot measure all 30 old v2 command-change task directories")
    median = int(statistics.median(sizes))
    raw_estimate = math.ceil(1.5 * 30 * median)
    aggregate_estimate = 30 * median
    result = {
        "measured_v2_task_count": len(sizes),
        "v2_task_size_min_bytes": min(sizes),
        "v2_task_size_median_bytes": median,
        "v2_task_size_max_bytes": max(sizes),
        "v3_raw_estimate_bytes": raw_estimate,
        "aggregate_estimate_bytes": aggregate_estimate,
        "total_estimate_bytes": raw_estimate + aggregate_estimate,
        "required_reserve_bytes": 2 * 1024**3,
        "launch_required_free_bytes": raw_estimate + aggregate_estimate + 2 * 1024**3,
        "formula": "1.5 * 30 * median(v2 task bytes) + aggregate estimate + 2 GiB reserve",
    }
    atomic_write_json(output_root / "storage_estimate.json", result)
    return result


def measured_gpu_requirement(run_root: Path, output_root: Path) -> Dict[str, object]:
    candidates = [
        run_root / "evaluation_v2" / "gpu_peak_memory.tsv",
        run_root / "evaluation_v2" / "gpu_assignment.tsv",
    ]
    measured: List[float] = []
    for path in candidates:
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            for row in reader:
                for name in ("peak_memory_used_mib", "peak_memory_used", "peak_memory_mib"):
                    value = row.get(name)
                    if value:
                        try:
                            number = float(value)
                        except ValueError:
                            continue
                        if math.isfinite(number) and number > 0:
                            measured.append(number)
    peak = max(measured) if measured else None
    required = max(1.25 * peak, 8192.0) if peak is not None else 8192.0
    result = {
        "measured_v2_peak_memory_mib": peak,
        "required_free_memory_mib": math.ceil(required),
        "rule": "max(1.25 * measured single-task peak, 8 GiB); 8 GiB fallback",
        "source": "evaluation-v2 GPU logs" if peak is not None else "no usable v2 peak record; fallback",
    }
    atomic_write_json(output_root / "gpu_memory_requirement.json", result)
    return result


def prepare(run_root: Path, output_root: Path) -> Dict[Tuple[str, int], Dict[str, object]]:
    checkpoints = prepare_checkpoints(run_root, output_root)
    ranges = training_ranges(run_root)
    sequence_dir = output_root / "command_sequences"
    sequence_csv = sequence_dir / "evaluation_seed_1.csv"
    sequence_manifest = sequence_dir / "evaluation_seed_1_manifest.json"
    sequence = write_command_sequence(sequence_csv, sequence_manifest, 1, ranges)
    estimate = storage_estimate(run_root, output_root)
    gpu = measured_gpu_requirement(run_root, output_root)
    atomic_write_json(
        output_root / "protocol_manifest.json",
        {
            "protocol_version": PROTOCOL_VERSION,
            "status": "prepared",
            "run_root": str(run_root),
            "output_root": str(output_root),
            "groups": list(GROUP_COEFFICIENTS),
            "training_seeds": list(TRAINING_SEEDS),
            "evaluation_seed": 1,
            "scenario": "command_change",
            "num_envs": FORMAL_NUM_ENVS,
            "eval_steps": FORMAL_EVAL_STEPS,
            "duration_seconds": 30.0,
            "episode_cap_steps": FORMAL_EPISODE_CAP_STEPS,
            "scheduled_global_switch_count": EXPECTED_GLOBAL_SWITCH_COUNT,
            "scheduled_env_switch_event_count": EXPECTED_ENV_SWITCH_EVENT_COUNT,
            "command_sequence": sequence,
            "storage_estimate": estimate,
            "gpu_memory_requirement": gpu,
            "statistical_unit": "training_seed",
        },
    )
    return checkpoints


def read_marker(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, value = line.split("\t", 1)
        values[key] = value
    return values


def validate_task(
    run_root: Path,
    output_root: Path,
    group: str,
    seed: int,
    require_marker: bool,
) -> Dict[str, object]:
    directory = task_directory(output_root, group, seed)
    required = (
        directory / "scenario_result.json",
        directory / "per_episode_results.csv",
        directory / "per_switch_events.csv",
        directory / "resolved_protocol.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing v3 task outputs: {missing}")
    checkpoint = expected_checkpoint(run_root, group, seed).resolve()
    checkpoint_hash = sha256_file(checkpoint)
    sequence_csv = output_root / "command_sequences" / "evaluation_seed_1.csv"
    sequence_manifest_path = output_root / "command_sequences" / "evaluation_seed_1_manifest.json"
    _, sequence_manifest = load_command_sequence(sequence_csv, sequence_manifest_path)
    result = read_json(directory / "scenario_result.json")
    missing_fields = sorted(set(RESULT_FIELDS) - set(result))
    if missing_fields:
        raise ValueError(f"{group}/seed_{seed} result fields missing: {missing_fields}")
    expected = {
        "protocol_version": PROTOCOL_VERSION,
        "group": group,
        "training_seed": seed,
        "evaluation_seed": 1,
        "scenario": "command_change",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "command_sequence_sha256": sequence_manifest["sequence_sha256"],
        "checkpoint_iteration": 3000,
        "num_envs": FORMAL_NUM_ENVS,
        "eval_steps": FORMAL_EVAL_STEPS,
        "episode_cap_steps": FORMAL_EPISODE_CAP_STEPS,
        "scheduled_global_switch_count": EXPECTED_GLOBAL_SWITCH_COUNT,
        "scheduled_env_switch_event_count": EXPECTED_ENV_SWITCH_EVENT_COUNT,
        "command_switch_count": EXPECTED_ENV_SWITCH_EVENT_COUNT,
        "initial_reset_suppressed_count": FORMAL_NUM_ENVS,
        "initialization_transition_excluded": 1,
        "process_local_cuda_index": 0,
    }
    for name, value in expected.items():
        if result.get(name) != value:
            raise ValueError(f"{group}/seed_{seed} {name}={result.get(name)!r}, expected {value!r}")
    if not math.isclose(float(result["duration_seconds"]), 30.0, abs_tol=1e-6):
        raise ValueError("v3 duration mismatch")
    if not math.isclose(float(result["policy_dt_seconds"]), 0.02, abs_tol=1e-8):
        raise ValueError("v3 policy dt mismatch")
    if not result["physical_gpu_uuid"] or int(result["physical_gpu_index"]) < 0:
        raise ValueError("physical GPU provenance is missing")
    if str(result["cuda_visible_devices"]) != str(result["physical_gpu_index"]):
        raise ValueError("physical and CUDA_VISIBLE_DEVICES provenance disagree")
    partition = sum(
        int(result[name])
        for name in ("settling_success_count", "settling_censored_count", "settling_excluded_count")
    )
    if partition != EXPECTED_ENV_SWITCH_EVENT_COUNT:
        raise ValueError("settling outcome partition mismatch")
    if int(result["post_switch_valid_event_count"]) <= 0 or result["post_switch_tracking_error"] is None:
        raise ValueError("post-switch endpoint is empty")

    with (directory / "per_episode_results.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != EpisodeEventTrackerV3.FIELDS:
            raise ValueError("v3 episode schema mismatch")
        episode_rows = list(reader)
    if len(episode_rows) != int(result["episode_count"]):
        raise ValueError("v3 episode row count mismatch")
    if any(int(row["episode_length_steps"]) <= 1 for row in episode_rows):
        raise ValueError("zero/one-step artificial episode in v3 output")

    event_ids = set()
    outcomes = {"success": 0, "censored": 0, "excluded": 0}
    event_count = 0
    min_delta = float(sequence_manifest["effective_min_delta_xy"])
    with (directory / "per_switch_events.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SwitchEventTracker.FIELDS:
            raise ValueError("v3 switch-event schema mismatch")
        for row in reader:
            event_count += 1
            event_id = row["switch_event_id"]
            if event_id in event_ids:
                raise ValueError("duplicate switch_event_id")
            event_ids.add(event_id)
            if row["protocol_version"] != PROTOCOL_VERSION:
                raise ValueError("switch event protocol mismatch")
            if row["checkpoint_sha256"] != checkpoint_hash:
                raise ValueError("switch event checkpoint hash mismatch")
            if row["command_sequence_sha256"] != sequence_manifest["sequence_sha256"]:
                raise ValueError("switch event command sequence hash mismatch")
            if float(row["delta_xy"]) + 1e-12 < min_delta:
                raise ValueError("switch event delta below formal minimum")
            outcome = row["outcome"]
            if outcome not in outcomes:
                raise ValueError(f"unknown switch event outcome {outcome}")
            outcomes[outcome] += 1
            for name, value in row.items():
                if value == "":
                    continue
                if name in {
                    "group", "scenario", "switch_event_id", "outcome", "exclusion_reason",
                    "checkpoint_path", "checkpoint_sha256", "command_sequence_sha256",
                    "protocol_version", "physical_gpu_uuid",
                }:
                    continue
                try:
                    number = float(value)
                except ValueError:
                    continue
                if not math.isfinite(number):
                    raise ValueError(f"nonfinite switch event field {name}")
    if event_count != EXPECTED_ENV_SWITCH_EVENT_COUNT:
        raise ValueError(f"v3 event rows={event_count}, expected 14848")
    if outcomes["success"] != int(result["settling_success_count"]):
        raise ValueError("success count mismatch")
    if outcomes["censored"] != int(result["settling_censored_count"]):
        raise ValueError("censored count mismatch")
    if outcomes["excluded"] != int(result["settling_excluded_count"]):
        raise ValueError("excluded count mismatch")

    marker_path = directory / "COMMAND_CHANGE_V3_TASK_DONE"
    if require_marker:
        if not marker_path.is_file():
            raise FileNotFoundError(marker_path)
        marker = read_marker(marker_path)
        expected_hashes = {
            "protocol_version": PROTOCOL_VERSION,
            "checkpoint_sha256": checkpoint_hash,
            "command_sequence_sha256": sequence_manifest["sequence_sha256"],
            "scenario_result_sha256": sha256_file(directory / "scenario_result.json"),
            "per_episode_results_sha256": sha256_file(directory / "per_episode_results.csv"),
            "per_switch_events_sha256": sha256_file(directory / "per_switch_events.csv"),
            "resolved_protocol_sha256": sha256_file(directory / "resolved_protocol.json"),
        }
        for name, value in expected_hashes.items():
            if marker.get(name) != value:
                raise ValueError(f"task marker {name} mismatch")
    return result


def iter_event_rows(output_root: Path) -> Iterator[Dict[str, str]]:
    for group in GROUP_COEFFICIENTS:
        for seed in TRAINING_SEEDS:
            path = task_directory(output_root, group, seed) / "per_switch_events.csv"
            with path.open(newline="", encoding="utf-8") as stream:
                yield from csv.DictReader(stream)


def aggregate(run_root: Path, output_root: Path) -> None:
    results = [
        validate_task(run_root, output_root, group, seed, require_marker=True)
        for group in GROUP_COEFFICIENTS
        for seed in TRAINING_SEEDS
    ]
    if len(results) != 30:
        raise AssertionError("expected 30 v3 results")
    atomic_write_csv(output_root / "per_run_results.csv", RESULT_FIELDS, results)
    atomic_write_csv(
        output_root / "per_switch_events.csv",
        SwitchEventTracker.FIELDS,
        iter_event_rows(output_root),
    )
    manifest = read_json(output_root / "protocol_manifest.json")
    manifest["status"] = "30_tasks_aggregated_and_scientifically_validated"
    manifest["completed_task_count"] = 30
    manifest["per_run_results_sha256"] = sha256_file(output_root / "per_run_results.csv")
    manifest["per_switch_events_sha256"] = sha256_file(output_root / "per_switch_events.csv")
    atomic_write_json(output_root / "protocol_manifest.json", manifest)
    atomic_write_text(
        output_root / "COMMAND_CHANGE_V3_DONE",
        "\n".join(
            (
                f"protocol_version\t{PROTOCOL_VERSION}",
                "completed_task_count\t30",
                f"per_run_results_sha256\t{manifest['per_run_results_sha256']}",
                f"per_switch_events_sha256\t{manifest['per_switch_events_sha256']}",
                "",
            )
        ),
    )


def main() -> None:
    args = parse_args()
    run_root, output_root = resolve_roots(args)
    if args.validate_task_output or args.validate_task:
        if not (output_root / "protocol_manifest.json").is_file():
            raise FileNotFoundError(output_root / "protocol_manifest.json")
        if args.task_group is None or args.task_seed is None:
            raise ValueError("task validation requires --task-group and --task-seed")
        validate_task(
            run_root,
            output_root,
            args.task_group,
            args.task_seed,
            require_marker=args.validate_task,
        )
        print(f"validated {args.task_group}/seed_{args.task_seed}")
        return
    prepare(run_root, output_root)
    if args.prepare_only:
        print(f"prepared command-change-v3 in {output_root}")
        return
    aggregate(run_root, output_root)
    print(f"validated and aggregated 30 command-change-v3 tasks in {output_root}")


if __name__ == "__main__":
    main()
