#!/usr/bin/env python3
"""Validate, aggregate, and report the formal reward-allocation evaluation-v2.

The script is simulator-free.  Its inferential unit is one training seed; the
512 parallel environments are never treated as independent statistical
samples.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from legged_gym.scripts.eval_metrics_v2 import (  # noqa: E402
    EVALUATION_SEEDS,
    FORMAL_DURATION_SECONDS,
    FORMAL_EPISODE_CAP_SECONDS,
    FORMAL_EVAL_STEPS,
    FORMAL_NUM_ENVS,
    GROUP_COEFFICIENTS,
    METRIC_DEFINITIONS,
    PROTOCOL_VERSION,
    SCENARIOS,
    TRAINING_SEEDS,
    EpisodeEventTracker,
    RecoveryEventTracker,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    render_metric_definitions_markdown,
    sha256_file,
)


DEFAULT_RUN_ROOT = REPO_ROOT / "runs" / "reward_allocation_full_20260827_211633"
EXPECTED_EPISODE_CAP_STEPS = 1502
COMPARISONS = (
    ("cooperative", "same_sign"),
    ("cooperative", "one_sided"),
    ("cooperative", "asymmetric_non_zero_sum"),
    ("cooperative", "proposed_zero_sum"),
    ("proposed_zero_sum", "asymmetric_non_zero_sum"),
    ("proposed_zero_sum", "reversed_zero_sum"),
    ("proposed_zero_sum", "same_sign"),
    ("proposed_zero_sum", "one_sided"),
)

# These are the formal result columns that enter seed-level summaries.  Counts
# remain useful descriptive endpoints even though their distributions are not
# Gaussian; the paired permutation test makes no Gaussian assumption.
FORMAL_METRICS = (
    "velocity_tracking_error",
    "foot_slip",
    "pitch_rms",
    "post_switch_tracking_error",
    "settling_time",
    "stance_reward",
    "swing_reward",
    "joint_reward",
    "raw_q_mean",
    "raw_q_abs_mean",
    "clipped_q_mean",
    "clipped_q_abs_mean",
    "q_clip_fraction",
    "stance_q_contribution_mean",
    "swing_q_contribution_mean",
    "allocated_q_sum_mean",
    "allocated_q_sum_abs_mean",
    "allocated_q_l1_mean",
    "episode_count",
    "fall_event_count",
    "falls_per_100_episodes",
    "survival_rate_at_1500",
    "first_fall_time_steps",
    "first_fall_time_seconds",
    "time_limit_event_count",
    "censored_episode_count",
    "mean_episode_length",
    "recovery_attempt_count",
    "recovery_success_count",
    "recovery_failure_count",
    "recovery_censored_count",
    "recovery_success_rate",
    "recovery_time_success_mean_seconds",
    "recovery_time_success_median_seconds",
)

RESULT_FIELDS = (
    "protocol_version",
    "group",
    "training_seed",
    "evaluation_seed",
    "scenario",
    "checkpoint_path",
    "checkpoint_sha256",
    "checkpoint_iteration",
    "num_envs",
    "eval_steps",
    "policy_dt_seconds",
    "duration_seconds",
    "episode_cap_steps",
    "episode_cap_seconds",
    "q_stance_coef",
    "q_swing_coef",
    "allocation_sum",
    "allocation_gap",
    "abs_allocation_strength",
    "initial_reset_suppressed_count",
    "valid_episode_count",
    "first_fall_observed",
    "recovery_window_steps",
    "initialization_transition_excluded",
) + FORMAL_METRICS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--initialize-only", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def resolve_roots(args: argparse.Namespace) -> Tuple[Path, Path]:
    run_root = args.run_root.expanduser().resolve()
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root
        else run_root / "evaluation_v2"
    )
    if output_root != run_root / "evaluation_v2" and "evaluation_v2" not in output_root.parts:
        raise ValueError("output root must be an isolated evaluation_v2 path")
    output_root.mkdir(parents=True, exist_ok=True)
    return run_root, output_root


def expected_checkpoint(run_root: Path, group: str, seed: int) -> Path:
    return run_root / "runs" / group / f"seed_{seed}" / "model_3000.pt"


def scenario_directory(output_root: Path, group: str, seed: int, scenario: str) -> Path:
    return output_root / "runs" / group / f"seed_{seed}" / scenario


def protocol_manifest(run_root: Path, output_root: Path, status: str) -> Dict[str, object]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "status": status,
        "run_root": str(run_root),
        "output_root": str(output_root),
        "checkpoint_iteration": 3000,
        "groups": list(GROUP_COEFFICIENTS),
        "group_coefficients": {
            group: {"q_stance_coef": values[0], "q_swing_coef": values[1]}
            for group, values in GROUP_COEFFICIENTS.items()
        },
        "training_seeds": list(TRAINING_SEEDS),
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "scenarios": list(SCENARIOS),
        "num_envs": FORMAL_NUM_ENVS,
        "horizon_policy_steps": FORMAL_EVAL_STEPS,
        "policy_dt_seconds": FORMAL_DURATION_SECONDS / FORMAL_EVAL_STEPS,
        "duration_seconds": FORMAL_DURATION_SECONDS,
        "episode_cap_steps": EXPECTED_EPISODE_CAP_STEPS,
        "episode_cap_seconds": FORMAL_EPISODE_CAP_SECONDS,
        "expected_checkpoint_count": len(GROUP_COEFFICIENTS) * len(TRAINING_SEEDS),
        "expected_scenario_count": (
            len(GROUP_COEFFICIENTS)
            * len(TRAINING_SEEDS)
            * len(EVALUATION_SEEDS)
            * len(SCENARIOS)
        ),
        "statistical_unit": "training_seed",
        "paired_difference_definition": "group_b minus group_a, matched by training seed",
        "test": "exact two-sided paired sign-permutation test (2^5 assignments)",
        "bootstrap": "exact nonparametric bootstrap distribution over all 5^5 seed resamples",
        "comparisons": [f"{left} vs {right}" for left, right in COMPARISONS],
        "initialization_transition": "explicit env.reset transition excluded before the 1500 policy actions",
        "recovery_window_steps": 100,
    }


def initialize(run_root: Path, output_root: Path, status: str) -> None:
    atomic_write_json(
        output_root / "protocol_manifest.json",
        protocol_manifest(run_root, output_root, status),
    )
    atomic_write_text(
        output_root / "metric_definitions.md",
        render_metric_definitions_markdown(),
    )


def prepare_checkpoint_manifest(run_root: Path, output_root: Path) -> Dict[Tuple[str, int], Dict[str, str]]:
    rows: List[Dict[str, object]] = []
    manifest: Dict[Tuple[str, int], Dict[str, str]] = {}
    missing: List[str] = []
    for group in GROUP_COEFFICIENTS:
        for seed in TRAINING_SEEDS:
            checkpoint = expected_checkpoint(run_root, group, seed)
            if not checkpoint.is_file():
                missing.append(str(checkpoint))
                continue
            digest = sha256_file(checkpoint)
            row = {
                "group": group,
                "training_seed": seed,
                "checkpoint_iteration": 3000,
                "checkpoint_path": str(checkpoint.resolve()),
                "checkpoint_sha256": digest,
                "size_bytes": checkpoint.stat().st_size,
            }
            rows.append(row)
            manifest[(group, seed)] = {key: str(value) for key, value in row.items()}
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"missing {len(missing)} final checkpoints:\n{preview}")
    if len(rows) != 30:
        raise AssertionError(f"expected 30 checkpoints, found {len(rows)}")
    atomic_write_csv(
        output_root / "checkpoint_manifest.tsv",
        (
            "group",
            "training_seed",
            "checkpoint_iteration",
            "checkpoint_path",
            "checkpoint_sha256",
            "size_bytes",
        ),
        rows,
        delimiter="\t",
    )
    return manifest


def finite_number(value: object, context: str) -> float:
    if isinstance(value, bool):
        return float(value)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return number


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
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    reject_nonfinite(value, str(path))
    return value


def read_csv_rows(path: Path, expected_fields: Sequence[str]) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != tuple(expected_fields):
            raise ValueError(
                f"{path} schema mismatch: {reader.fieldnames!r} != {list(expected_fields)!r}"
            )
        return list(reader)


def validate_result(
    result: Mapping[str, object],
    group: str,
    seed: int,
    scenario: str,
    checkpoint: Mapping[str, str],
) -> None:
    required = set(RESULT_FIELDS)
    missing = sorted(required - set(result))
    if missing:
        raise ValueError(f"{group}/{seed}/{scenario} missing result fields: {missing}")
    expected_metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "group": group,
        "training_seed": seed,
        "evaluation_seed": EVALUATION_SEEDS[0],
        "scenario": scenario,
        "checkpoint_iteration": 3000,
        "num_envs": FORMAL_NUM_ENVS,
        "eval_steps": FORMAL_EVAL_STEPS,
        "episode_cap_steps": EXPECTED_EPISODE_CAP_STEPS,
        "checkpoint_path": checkpoint["checkpoint_path"],
        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
    }
    for name, expected in expected_metadata.items():
        actual = result.get(name)
        if actual != expected:
            raise ValueError(
                f"{group}/{seed}/{scenario} {name}: got {actual!r}, expected {expected!r}"
            )
    # env.dt is materialized through a float32 simulator value.  The formal
    # 0.02 s step is therefore serialized as 0.019999999552965164, and the
    # measured 1500-step horizon as 29.999999329447746 s.  Validate that
    # representation without requiring decimal-exact binary storage.
    if not math.isclose(
        finite_number(result["duration_seconds"], "duration"),
        30.0,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise ValueError("evaluation duration is not exactly 30 seconds")
    if not math.isclose(
        finite_number(result["policy_dt_seconds"], "dt"),
        0.02,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise ValueError("policy dt is not exactly 0.02 seconds")
    if int(result["initial_reset_suppressed_count"]) != FORMAL_NUM_ENVS:
        raise ValueError("initial reset suppression count must be 512")
    if int(result["initialization_transition_excluded"]) != 1:
        raise ValueError("initialization transition was not excluded")
    expected_a, expected_b = GROUP_COEFFICIENTS[group]
    if not math.isclose(finite_number(result["q_stance_coef"], "a"), expected_a, abs_tol=1e-12):
        raise ValueError("q_stance_coef mismatch")
    if not math.isclose(finite_number(result["q_swing_coef"], "b"), expected_b, abs_tol=1e-12):
        raise ValueError("q_swing_coef mismatch")
    attempts = int(result["recovery_attempt_count"])
    closed = (
        int(result["recovery_success_count"])
        + int(result["recovery_failure_count"])
        + int(result["recovery_censored_count"])
    )
    if attempts != closed:
        raise ValueError("recovery attempt identity is violated")
    if abs(expected_a + expected_b) < 1e-12:
        if abs(finite_number(result["allocated_q_sum_abs_mean"], "allocated q abs")) > 1e-9:
            raise ValueError("zero-sum allocation has nonzero allocated_q_sum_abs_mean")
    for metric in FORMAL_METRICS:
        value = result.get(metric)
        if value is not None:
            finite_number(value, f"{group}/{seed}/{scenario}.{metric}")


def collect_results(
    output_root: Path,
    checkpoints: Mapping[Tuple[str, int], Mapping[str, str]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, str]], List[Dict[str, str]]]:
    results: List[Dict[str, object]] = []
    episode_rows: List[Dict[str, str]] = []
    recovery_rows: List[Dict[str, str]] = []
    for group in GROUP_COEFFICIENTS:
        for seed in TRAINING_SEEDS:
            for scenario in SCENARIOS:
                directory = scenario_directory(output_root, group, seed, scenario)
                marker = directory / "SCENARIO_COMPLETE"
                result_path = directory / "scenario_result.json"
                if not marker.is_file() or not result_path.is_file():
                    raise FileNotFoundError(f"incomplete evaluation: {group}/{seed}/{scenario}")
                result = read_json(result_path)
                validate_result(result, group, seed, scenario, checkpoints[(group, seed)])
                results.append(dict(result))

                task_episode_rows = read_csv_rows(
                    directory / "per_episode_results.csv", EpisodeEventTracker.FIELDS
                )
                if len(task_episode_rows) != int(result["episode_count"]):
                    raise ValueError(f"episode row count mismatch in {directory}")
                episode_rows.extend(task_episode_rows)

                task_recovery_rows = read_csv_rows(
                    directory / "recovery_events.csv", RecoveryEventTracker.FIELDS
                )
                if len(task_recovery_rows) != int(result["recovery_attempt_count"]):
                    raise ValueError(f"recovery row count mismatch in {directory}")
                recovery_rows.extend(task_recovery_rows)
    if len(results) != 120:
        raise AssertionError(f"expected exactly 120 results, found {len(results)}")
    identities = {
        (row["group"], int(row["training_seed"]), row["scenario"]) for row in results
    }
    if len(identities) != 120:
        raise AssertionError("duplicate group/seed/scenario result detected")
    return results, episode_rows, recovery_rows


def percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires values")
    position = (len(sorted_values) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def exact_bootstrap_mean_ci(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        raise ValueError("bootstrap requires values")
    n = len(values)
    means = sorted(
        sum(values[index] for index in sample) / n
        for sample in itertools.product(range(n), repeat=n)
    )
    return percentile(means, 0.025), percentile(means, 0.975)


def exact_paired_permutation_p(differences: Sequence[float]) -> float:
    if not differences:
        raise ValueError("paired test requires differences")
    observed = abs(statistics.mean(differences))
    tolerance = 1e-15
    null_values = [
        abs(statistics.mean(sign * value for sign, value in zip(signs, differences)))
        for signs in itertools.product((-1.0, 1.0), repeat=len(differences))
    ]
    return sum(value + tolerance >= observed for value in null_values) / len(null_values)


def summarize(
    results: Sequence[Mapping[str, object]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    seed_rows: List[Dict[str, object]] = []
    values_by_key: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    for result in results:
        group = str(result["group"])
        scenario = str(result["scenario"])
        seed = int(result["training_seed"])
        for metric in FORMAL_METRICS:
            value = result.get(metric)
            if value is None:
                continue
            number = finite_number(value, f"seed summary {group}/{seed}/{scenario}/{metric}")
            seed_rows.append(
                {
                    "group": group,
                    "training_seed": seed,
                    "evaluation_seed": EVALUATION_SEEDS[0],
                    "scenario": scenario,
                    "metric": metric,
                    "value": number,
                }
            )
            values_by_key[(group, scenario, metric)].append(number)

    group_rows: List[Dict[str, object]] = []
    for (group, scenario, metric), values in sorted(values_by_key.items()):
        if len(values) != len(TRAINING_SEEDS):
            raise ValueError(
                f"{group}/{scenario}/{metric} has {len(values)} seed values, expected 5"
            )
        ci_low, ci_high = exact_bootstrap_mean_ci(values)
        group_rows.append(
            {
                "group": group,
                "scenario": scenario,
                "metric": metric,
                "preferred_direction": METRIC_DEFINITIONS.get(metric, {}).get(
                    "direction", "descriptive"
                ),
                "n_training_seeds": len(values),
                "mean": statistics.mean(values),
                "std": statistics.stdev(values),
                "median": statistics.median(values),
                "bootstrap_ci95_low": ci_low,
                "bootstrap_ci95_high": ci_high,
            }
        )
    return seed_rows, group_rows


def paired_statistics(
    results: Sequence[Mapping[str, object]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    lookup = {
        (str(row["group"]), int(row["training_seed"]), str(row["scenario"])): row
        for row in results
    }
    paired_rows: List[Dict[str, object]] = []
    test_rows: List[Dict[str, object]] = []
    for group_a, group_b in COMPARISONS:
        comparison = f"{group_a} vs {group_b}"
        for scenario in SCENARIOS:
            for metric in FORMAL_METRICS:
                pairs: List[Tuple[int, float, float]] = []
                for seed in TRAINING_SEEDS:
                    value_a = lookup[(group_a, seed, scenario)].get(metric)
                    value_b = lookup[(group_b, seed, scenario)].get(metric)
                    if value_a is None or value_b is None:
                        continue
                    pairs.append(
                        (
                            seed,
                            finite_number(value_a, "paired value a"),
                            finite_number(value_b, "paired value b"),
                        )
                    )
                if not pairs:
                    continue
                if len(pairs) != len(TRAINING_SEEDS):
                    raise ValueError(
                        f"{comparison}/{scenario}/{metric} has incomplete seed pairing"
                    )
                differences = [right - left for _, left, right in pairs]
                for seed, value_a, value_b in pairs:
                    paired_rows.append(
                        {
                            "comparison": comparison,
                            "group_a": group_a,
                            "group_b": group_b,
                            "training_seed": seed,
                            "scenario": scenario,
                            "metric": metric,
                            "group_a_value": value_a,
                            "group_b_value": value_b,
                            "paired_difference_b_minus_a": value_b - value_a,
                        }
                    )
                diff_mean = statistics.mean(differences)
                diff_std = statistics.stdev(differences)
                ci_low, ci_high = exact_bootstrap_mean_ci(differences)
                effect = diff_mean / diff_std if diff_std > 0.0 else None
                test_rows.append(
                    {
                        "comparison": comparison,
                        "group_a": group_a,
                        "group_b": group_b,
                        "scenario": scenario,
                        "metric": metric,
                        "preferred_direction": METRIC_DEFINITIONS.get(metric, {}).get(
                            "direction", "descriptive"
                        ),
                        "n_paired_training_seeds": len(differences),
                        "mean_group_a": statistics.mean(left for _, left, _ in pairs),
                        "mean_group_b": statistics.mean(right for _, _, right in pairs),
                        "mean_paired_difference_b_minus_a": diff_mean,
                        "median_paired_difference_b_minus_a": statistics.median(differences),
                        "paired_difference_ci95_low": ci_low,
                        "paired_difference_ci95_high": ci_high,
                        "exact_paired_permutation_p_two_sided": exact_paired_permutation_p(
                            differences
                        ),
                        "effect_size_cohen_dz": effect,
                    }
                )
    return paired_rows, test_rows


def result_winner(row: Mapping[str, object]) -> str:
    direction = str(row["preferred_direction"])
    if direction == "descriptive":
        return "descriptive"
    mean_a = float(row["mean_group_a"])
    mean_b = float(row["mean_group_b"])
    if math.isclose(mean_a, mean_b, rel_tol=0.0, abs_tol=1e-15):
        return "tie"
    if direction == "higher":
        return str(row["group_a"] if mean_a > mean_b else row["group_b"])
    if direction == "lower":
        return str(row["group_a"] if mean_a < mean_b else row["group_b"])
    return "descriptive"


def comparison_evidence(
    test_rows: Sequence[Mapping[str, object]], group_a: str, group_b: str
) -> str:
    relevant = [
        row
        for row in test_rows
        if row["group_a"] == group_a
        and row["group_b"] == group_b
        and row["preferred_direction"] in ("higher", "lower")
    ]
    significant = [
        row
        for row in relevant
        if float(row["exact_paired_permutation_p_two_sided"]) <= 0.05
    ]
    wins_a = sum(result_winner(row) == group_a for row in significant)
    wins_b = sum(result_winner(row) == group_b for row in significant)
    return (
        f"Across {len(relevant)} applicable scenario-metric endpoints, "
        f"{len(significant)} reached exact paired p<=0.05: "
        f"{group_a} won {wins_a}, {group_b} won {wins_b}, and the rest tied."
    )


def render_final_report(
    results: Sequence[Mapping[str, object]],
    group_rows: Sequence[Mapping[str, object]],
    test_rows: Sequence[Mapping[str, object]],
) -> str:
    proposed_rows = [
        row
        for row in test_rows
        if "proposed_zero_sum" in (row["group_a"], row["group_b"])
        and row["preferred_direction"] in ("higher", "lower")
    ]
    significant_proposed = [
        row
        for row in proposed_rows
        if float(row["exact_paired_permutation_p_two_sided"]) <= 0.05
    ]
    wins = [row for row in significant_proposed if result_winner(row) == "proposed_zero_sum"]
    losses = [
        row
        for row in significant_proposed
        if result_winner(row) not in ("proposed_zero_sum", "tie", "descriptive")
    ]

    def endpoint_list(rows: Sequence[Mapping[str, object]]) -> str:
        if not rows:
            return "None at the pre-specified exact p<=0.05 threshold."
        return ", ".join(
            sorted({f"{row['scenario']}/{row['metric']}" for row in rows})
        )

    lines = [
        "# Reward-allocation evaluation-v2 final report",
        "",
        f"Protocol: `{PROTOCOL_VERSION}`.",
        "",
        f"Validated {len(results)} scenario evaluations from 30 checkpoint files. Each group has five independent training seeds; environment replicas are not inference units.",
        "",
        "Group summaries report mean, sample standard deviation, median, and an exact nonparametric 95% bootstrap interval over all 5^5 seed resamples. Paired tests use the five seed-matched differences and all 2^5 sign permutations. The reported effect is Cohen's dz (mean paired difference / sample SD of paired differences); it is blank when the paired SD is zero.",
        "",
        "## Pre-specified comparisons",
        "",
    ]
    for left, right in COMPARISONS:
        lines.append(f"- **{left} vs {right}:** {comparison_evidence(test_rows, left, right)}")
    lines.extend(
        [
            "",
            "## Answers to the method questions",
            "",
            "1. **Is q_t useful as an extra shaping signal?** "
            + comparison_evidence(test_rows, "cooperative", "proposed_zero_sum"),
            "2. **Is role asymmetry already sufficient?** Evidence is separated rather than inferred from reward alone. "
            + comparison_evidence(test_rows, "proposed_zero_sum", "one_sided"),
            "3. **Is one-positive/one-negative allocation useful?** "
            + comparison_evidence(test_rows, "proposed_zero_sum", "same_sign"),
            "4. **Does strict zero-sum beat non-zero-sum asymmetry?** "
            + comparison_evidence(test_rows, "proposed_zero_sum", "asymmetric_non_zero_sum"),
            "5. **Does the original sign direction beat the reversal?** "
            + comparison_evidence(test_rows, "proposed_zero_sum", "reversed_zero_sum"),
            "6. **Which endpoints improve for the proposed method?** " + endpoint_list(wins),
            "7. **Which endpoints are sacrificed by the proposed method?** " + endpoint_list(losses),
            "",
            "These answers use tracking, stability, event, recovery, switching, and reward endpoints—not joint reward alone. With only five training seeds, non-significant differences are reported as inconclusive, not evidence of equivalence.",
            "",
            "## Output tables",
            "",
            "See `per_run_results.csv`, `seed_summary.csv`, `group_summary.csv`, `paired_comparisons.csv`, and `statistical_tests.csv` for the complete auditable values.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_outputs(
    output_root: Path,
    results: Sequence[Mapping[str, object]],
    episode_rows: Sequence[Mapping[str, str]],
    recovery_rows: Sequence[Mapping[str, str]],
) -> None:
    seed_rows, group_rows = summarize(results)
    paired_rows, test_rows = paired_statistics(results)
    atomic_write_csv(output_root / "per_episode_results.csv", EpisodeEventTracker.FIELDS, episode_rows)
    atomic_write_csv(output_root / "recovery_events.csv", RecoveryEventTracker.FIELDS, recovery_rows)
    atomic_write_csv(output_root / "per_run_results.csv", RESULT_FIELDS, results)
    atomic_write_csv(
        output_root / "seed_summary.csv",
        ("group", "training_seed", "evaluation_seed", "scenario", "metric", "value"),
        seed_rows,
    )
    atomic_write_csv(
        output_root / "group_summary.csv",
        (
            "group",
            "scenario",
            "metric",
            "preferred_direction",
            "n_training_seeds",
            "mean",
            "std",
            "median",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
        ),
        group_rows,
    )
    atomic_write_csv(
        output_root / "paired_comparisons.csv",
        (
            "comparison",
            "group_a",
            "group_b",
            "training_seed",
            "scenario",
            "metric",
            "group_a_value",
            "group_b_value",
            "paired_difference_b_minus_a",
        ),
        paired_rows,
    )
    atomic_write_csv(
        output_root / "statistical_tests.csv",
        (
            "comparison",
            "group_a",
            "group_b",
            "scenario",
            "metric",
            "preferred_direction",
            "n_paired_training_seeds",
            "mean_group_a",
            "mean_group_b",
            "mean_paired_difference_b_minus_a",
            "median_paired_difference_b_minus_a",
            "paired_difference_ci95_low",
            "paired_difference_ci95_high",
            "exact_paired_permutation_p_two_sided",
            "effect_size_cohen_dz",
        ),
        test_rows,
    )
    atomic_write_text(
        output_root / "final_report_v2.md",
        render_final_report(results, group_rows, test_rows),
    )
    required = (
        "protocol_manifest.json",
        "metric_definitions.md",
        "checkpoint_manifest.tsv",
        "per_episode_results.csv",
        "recovery_events.csv",
        "per_run_results.csv",
        "seed_summary.csv",
        "group_summary.csv",
        "paired_comparisons.csv",
        "statistical_tests.csv",
        "final_report_v2.md",
    )
    absent = [name for name in required if not (output_root / name).is_file()]
    if absent:
        raise AssertionError(f"aggregation output schema incomplete: {absent}")


def main() -> None:
    args = parse_args()
    run_root, output_root = resolve_roots(args)
    initialize(run_root, output_root, "initialized")
    if args.initialize_only:
        print(f"initialized evaluation-v2 metadata in {output_root}")
        return
    checkpoints = prepare_checkpoint_manifest(run_root, output_root)
    initialize(run_root, output_root, "checkpoints_verified")
    if args.prepare_only:
        print(f"verified 30 checkpoints and wrote {output_root / 'checkpoint_manifest.tsv'}")
        return
    results, episode_rows, recovery_rows = collect_results(output_root, checkpoints)
    write_outputs(output_root, results, episode_rows, recovery_rows)
    initialize(run_root, output_root, "aggregated_and_schema_validated")
    print(f"validated and aggregated 120 evaluation-v2 results in {output_root}")


if __name__ == "__main__":
    main()
