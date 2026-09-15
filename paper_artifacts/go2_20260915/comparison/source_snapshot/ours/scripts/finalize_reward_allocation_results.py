#!/usr/bin/env python3
"""Build the scenario-composed final evaluation manifest without copying raw data."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from legged_gym.scripts.command_schedule_v3 import (  # noqa: E402
    PROTOCOL_VERSION as V3_PROTOCOL,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from legged_gym.scripts.eval_metrics_v2 import (  # noqa: E402
    GROUP_COEFFICIENTS,
    PROTOCOL_VERSION as V2_PROTOCOL,
    TRAINING_SEEDS,
    EpisodeEventTracker,
    RecoveryEventTracker,
)
from scripts.aggregate_command_change_v3 import validate_task as validate_v3_task  # noqa: E402
from scripts.aggregate_reward_allocation_eval_v2 import (  # noqa: E402
    read_csv_rows,
    read_json,
    validate_result,
)


DEFAULT_RUN_ROOT = REPO_ROOT / "runs" / "reward_allocation_full_20260827_211633"
VALID_V2_SCENARIOS = ("nominal", "low_friction", "push_disturbance")
MANIFEST_FIELDS = (
    "scenario", "group", "training_seed", "evaluation_seed", "protocol_version",
    "result_path", "result_sha256", "episode_path", "episode_sha256",
    "event_path", "event_sha256", "completion_marker_path", "completion_marker_sha256",
    "checkpoint_path", "checkpoint_sha256", "command_sequence_sha256",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--v3-output-root", type=Path)
    parser.add_argument("--prepare-v2-only", action="store_true")
    return parser.parse_args()


def v2_checkpoints(run_root: Path) -> Dict[Tuple[str, int], Dict[str, str]]:
    path = run_root / "evaluation_v2" / "checkpoint_manifest.tsv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    result = {(row["group"], int(row["training_seed"])): row for row in rows}
    if len(result) != 30:
        raise ValueError("evaluation-v2 checkpoint manifest is not exactly 30 rows")
    for (group, seed), row in result.items():
        checkpoint = Path(row["checkpoint_path"])
        if sha256_file(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError(f"checkpoint hash mismatch for {group}/seed_{seed}")
    return result


def validate_v2_90(run_root: Path) -> List[Dict[str, object]]:
    root = run_root / "evaluation_v2"
    checkpoints = v2_checkpoints(run_root)
    rows: List[Dict[str, object]] = []
    identities = set()
    for group in GROUP_COEFFICIENTS:
        for seed in TRAINING_SEEDS:
            for scenario in VALID_V2_SCENARIOS:
                identity = (scenario, group, seed)
                if identity in identities:
                    raise ValueError(f"duplicate v2 identity {identity}")
                identities.add(identity)
                directory = root / "runs" / group / f"seed_{seed}" / scenario
                marker = directory / "SCENARIO_COMPLETE"
                result_path = directory / "scenario_result.json"
                episode_path = directory / "per_episode_results.csv"
                recovery_path = directory / "recovery_events.csv"
                for path in (marker, result_path, episode_path, recovery_path):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                result = read_json(result_path)
                validate_result(result, group, seed, scenario, checkpoints[(group, seed)])
                episode_rows = read_csv_rows(episode_path, EpisodeEventTracker.FIELDS)
                recovery_rows = read_csv_rows(recovery_path, RecoveryEventTracker.FIELDS)
                if len(episode_rows) != int(result["episode_count"]):
                    raise ValueError(f"v2 episode row mismatch: {directory}")
                if len(recovery_rows) != int(result["recovery_attempt_count"]):
                    raise ValueError(f"v2 recovery row mismatch: {directory}")
                if any(int(row["episode_length_steps"]) <= 1 for row in episode_rows):
                    raise ValueError(f"v2 contains artificial zero/one-step episode: {directory}")
                rows.append(
                    {
                        "scenario": scenario,
                        "group": group,
                        "training_seed": seed,
                        "evaluation_seed": 1,
                        "protocol_version": V2_PROTOCOL,
                        "result_path": str(result_path.resolve()),
                        "result_sha256": sha256_file(result_path),
                        "episode_path": str(episode_path.resolve()),
                        "episode_sha256": sha256_file(episode_path),
                        "event_path": str(recovery_path.resolve()),
                        "event_sha256": sha256_file(recovery_path),
                        "completion_marker_path": str(marker.resolve()),
                        "completion_marker_sha256": sha256_file(marker),
                        "checkpoint_path": checkpoints[(group, seed)]["checkpoint_path"],
                        "checkpoint_sha256": checkpoints[(group, seed)]["checkpoint_sha256"],
                        "command_sequence_sha256": "",
                    }
                )
    if len(rows) != 90 or len(identities) != 90:
        raise AssertionError("valid v2 manifest must contain exactly 90 unique tasks")
    return rows


def write_v2_manifest(run_root: Path, rows: List[Mapping[str, object]]) -> Path:
    final_root = run_root / "evaluation_final"
    final_root.mkdir(parents=True, exist_ok=True)
    path = final_root / "valid_v2_manifest.tsv"
    atomic_write_csv(path, MANIFEST_FIELDS, rows, delimiter="\t")
    atomic_write_text(
        final_root / "valid_v2_quality_report.md",
        "\n".join(
            (
                "# Valid evaluation-v2 subset audit",
                "",
                "Exactly 90 unique tasks passed schema, checkpoint-hash, row-count, finite-value, and initialization-reset checks.",
                "",
                "Included scenarios: nominal, low_friction, push_disturbance (30 each).",
                "",
                "Excluded scenario: all 30 evaluation-v2 command_change tasks. They remain on disk as audit evidence and are not referenced here.",
                "",
            )
        ),
    )
    return path


def validate_v3_30(run_root: Path, v3_root: Path) -> List[Dict[str, object]]:
    if not (v3_root / "COMMAND_CHANGE_V3_DONE").is_file():
        raise FileNotFoundError(v3_root / "COMMAND_CHANGE_V3_DONE")
    rows: List[Dict[str, object]] = []
    for group in GROUP_COEFFICIENTS:
        for seed in TRAINING_SEEDS:
            result = validate_v3_task(run_root, v3_root, group, seed, True)
            directory = v3_root / "runs" / group / f"seed_{seed}" / "command_change"
            result_path = directory / "scenario_result.json"
            episode_path = directory / "per_episode_results.csv"
            event_path = directory / "per_switch_events.csv"
            marker = directory / "COMMAND_CHANGE_V3_TASK_DONE"
            rows.append(
                {
                    "scenario": "command_change",
                    "group": group,
                    "training_seed": seed,
                    "evaluation_seed": 1,
                    "protocol_version": V3_PROTOCOL,
                    "result_path": str(result_path.resolve()),
                    "result_sha256": sha256_file(result_path),
                    "episode_path": str(episode_path.resolve()),
                    "episode_sha256": sha256_file(episode_path),
                    "event_path": str(event_path.resolve()),
                    "event_sha256": sha256_file(event_path),
                    "completion_marker_path": str(marker.resolve()),
                    "completion_marker_sha256": sha256_file(marker),
                    "checkpoint_path": result["checkpoint_path"],
                    "checkpoint_sha256": result["checkpoint_sha256"],
                    "command_sequence_sha256": result["command_sequence_sha256"],
                }
            )
    if len(rows) != 30:
        raise AssertionError("valid v3 manifest must contain 30 tasks")
    return rows


def finalize(run_root: Path, v3_root: Path, v2_rows: List[Dict[str, object]]) -> None:
    final_root = run_root / "evaluation_final"
    v3_rows = validate_v3_30(run_root, v3_root)
    all_rows = v2_rows + v3_rows
    identities = {
        (row["scenario"], row["group"], int(row["training_seed"])) for row in all_rows
    }
    if len(all_rows) != 120 or len(identities) != 120:
        raise AssertionError("final evaluation is not 120 unique scenario/group/seed tasks")
    if any(
        row["scenario"] == "command_change" and row["protocol_version"] != V3_PROTOCOL
        for row in all_rows
    ):
        raise AssertionError("invalid evaluation-v2 command_change row entered final data")
    atomic_write_csv(final_root / "final_evaluation_manifest.tsv", MANIFEST_FIELDS, all_rows, delimiter="\t")
    atomic_write_json(
        final_root / "final_protocol_manifest.json",
        {
            "status": "120_tasks_scientifically_validated",
            "task_count": 120,
            "statistical_unit": "training_seed",
            "training_seed_count_per_group": 5,
            "scenario_protocols": {
                "nominal": V2_PROTOCOL,
                "low_friction": V2_PROTOCOL,
                "push_disturbance": V2_PROTOCOL,
                "command_change": V3_PROTOCOL,
            },
            "v3_output_root": str(v3_root),
        },
    )
    atomic_write_text(
        final_root / "data_provenance.md",
        "# Final evaluation data provenance\n\n"
        "This is a scenario-composed final protocol. Nominal, low-friction, and push-disturbance are the 90 validated evaluation-v2 tasks. Command-change is the 30 corrected command-change-v3 tasks. No scenario mixes versions, and the invalid v2 command-change files remain excluded audit evidence. Raw files are referenced by absolute path and SHA256 rather than copied.\n",
    )
    atomic_write_text(
        final_root / "data_quality_report.md",
        "# Final evaluation data quality\n\n"
        "Validated 120/120 unique tasks: 90 evaluation-v2 tasks and 30 command-change-v3 tasks. Checkpoint/result/event/episode hashes and schemas passed; no invalid v2 command-change result is present. The independent statistical unit is the training seed (n=5 per group), not the 512 environments.\n",
    )
    atomic_write_text(
        final_root / "FINAL_EVALUATION_DONE",
        f"task_count\t120\nmanifest_sha256\t{sha256_file(final_root / 'final_evaluation_manifest.tsv')}\n",
    )


def main() -> None:
    args = parse_args()
    run_root = args.run_root.expanduser().resolve()
    v3_root = (
        args.v3_output_root.expanduser().resolve()
        if args.v3_output_root else (run_root / "evaluation_command_v3").resolve()
    )
    v2_rows = validate_v2_90(run_root)
    path = write_v2_manifest(run_root, v2_rows)
    if args.prepare_v2_only:
        print(f"validated 90 evaluation-v2 tasks and wrote {path}")
        return
    finalize(run_root, v3_root, v2_rows)
    print(f"created {run_root / 'evaluation_final' / 'FINAL_EVALUATION_DONE'}")


if __name__ == "__main__":
    main()
