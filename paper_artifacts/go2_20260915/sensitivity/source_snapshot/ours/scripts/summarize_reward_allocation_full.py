#!/usr/bin/env python3
"""Aggregate the full paired-seed reward-allocation experiment."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


GROUPS = (
    "cooperative",
    "same_sign",
    "one_sided",
    "asymmetric_non_zero_sum",
    "proposed_zero_sum",
    "reversed_zero_sum",
)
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
METRICS = (
    "tracking_error",
    "foot_slip",
    "pitch_rms",
    "fall_rate",
    "episode_length",
    "recovery_success_rate",
    "recovery_time",
    "post_switch_tracking_error",
    "settling_time",
    "stance_reward",
    "swing_reward",
    "joint_reward",
    "allocated_q_sum",
    "q_clip_fraction",
    "falls_per_100_episodes",
    "survival_rate",
    "first_fall_time",
    "recovery_success_count",
    "recovery_failure_count",
)
TRAINING_TAGS = {
    "stance_reward": "MAPPO/Train/mean_stance_episode_reward",
    "swing_reward": "MAPPO/Train/mean_swing_episode_reward",
    "joint_reward": "MAPPO/Train/mean_joint_episode_reward",
    "allocated_q_sum": "MAPPO/Global/rew_allocated_q_sum",
    "q_clip_fraction": "MAPPO/Global/rew_q_clip_frac",
}
EXPECTED_EVAL_SCENARIOS = (
    "nominal",
    "low_friction",
    "push",
    "command_change",
)
# Direction used only for task-performance conclusions. Reward streams and q
# diagnostics remain in the tables but are not silently treated as objectives.
QUALITY_DIRECTIONS = {
    "tracking_error": "lower",
    "foot_slip": "lower",
    "pitch_rms": "lower",
    "fall_rate": "lower",
    "episode_length": "higher",
    "recovery_success_rate": "higher",
    "recovery_time": "lower",
    "post_switch_tracking_error": "lower",
    "settling_time": "lower",
    "falls_per_100_episodes": "lower",
    "survival_rate": "higher",
    "first_fall_time": "higher",
}
QUESTION_SPECS = (
    (
        "Is q_t itself effective?",
        (("cooperative", "proposed_zero_sum"),),
        "Primary paper-direction allocation versus the no-allocation control.",
    ),
    (
        "Is role asymmetry sufficient?",
        (
            ("cooperative", "one_sided"),
            ("same_sign", "one_sided"),
        ),
        "One-sided allocation versus no allocation and equal same-sign allocation.",
    ),
    (
        "Is one-positive/one-negative allocation effective?",
        (
            ("cooperative", "proposed_zero_sum"),
            ("cooperative", "asymmetric_non_zero_sum"),
        ),
        "Both opposite-sign groups versus the no-allocation control.",
    ),
    (
        "Is strict zero sum better than asymmetric non-zero-sum?",
        (("asymmetric_non_zero_sum", "proposed_zero_sum"),),
        "Strict zero sum is the candidate; asymmetric non-zero-sum is the reference.",
    ),
    (
        "Is the paper sign direction better than the reverse?",
        (("reversed_zero_sum", "proposed_zero_sum"),),
        "Paper direction is the candidate; reversed direction is the reference.",
    ),
)


def _float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _write_csv(path: Path, rows: Sequence[dict], preferred: Sequence[str] = ()) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(preferred)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _training_row(run_dir: Path, group: str, seed: int) -> dict:
    history = _read_csv(run_dir / "scalar_history.csv")
    if not history:
        return {}
    latest = {}
    for row in history:
        value = _float(row.get("value"))
        iteration = _float(row.get("iteration"))
        if value is None or iteration is None:
            continue
        tag = row.get("tag", "")
        if tag not in TRAINING_TAGS.values():
            continue
        previous = latest.get(tag)
        if previous is None or iteration > previous[0]:
            latest[tag] = (iteration, value)
    config_path = run_dir / "resolved_config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    result = {
        "run": f"{group}_seed{seed}",
        "group": group,
        "training_seed": seed,
        "scenario": "training_final",
        "q_stance_coef": config.get("a", ""),
        "q_swing_coef": config.get("b", ""),
        "allocation_sum": config.get("allocation_sum", ""),
        "allocation_gap": config.get("allocation_gap", ""),
        "abs_allocation_strength": config.get("abs_allocation_strength", ""),
    }
    for metric, tag in TRAINING_TAGS.items():
        result[metric] = latest.get(tag, (None, ""))[1]
    return result


def collect_rows(run_root: Path) -> List[dict]:
    rows = []
    for group in GROUPS:
        group_dir = run_root / "runs" / group
        if not group_dir.exists():
            continue
        for seed_dir in sorted(group_dir.glob("seed_*")):
            try:
                seed = int(seed_dir.name.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            for row in _read_csv(seed_dir / "eval_metrics.csv"):
                row = dict(row)
                row["group"] = group
                row["training_seed"] = seed
                rows.append(row)
            training = _training_row(seed_dir, group, seed)
            if training:
                rows.append(training)
    return rows


def bootstrap_ci(values: Sequence[float], samples: int = 5000) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(20260827)
    means = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(statistics.mean(draw))
    means.sort()
    low = means[int(0.025 * (len(means) - 1))]
    high = means[int(0.975 * (len(means) - 1))]
    return low, high


def descriptive(values: Sequence[float], bootstrap_samples: int) -> dict:
    low, high = bootstrap_ci(values, bootstrap_samples)
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else float("nan"),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values) if values else float("nan"),
        "ci95_low": low,
        "ci95_high": high,
    }


def exact_paired_permutation_pvalue(differences: Sequence[float]) -> float:
    if not differences:
        return float("nan")
    observed = abs(statistics.mean(differences))
    exceed = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        permuted = abs(
            statistics.mean([sign * value for sign, value in zip(signs, differences)])
        )
        exceed += int(permuted >= observed - 1e-15)
        total += 1
    return exceed / total


def paired_effect_size(differences: Sequence[float]) -> float:
    if not differences:
        return float("nan")
    if len(differences) < 2:
        return 0.0
    spread = statistics.stdev(differences)
    if spread == 0.0:
        return 0.0 if statistics.mean(differences) == 0.0 else math.copysign(
            float("inf"), statistics.mean(differences)
        )
    return statistics.mean(differences) / spread


def _direct_evidence(test_rows: Sequence[dict], comparisons) -> List[dict]:
    """Standardize comparisons as candidate minus reference and score direction."""

    evidence = []
    for reference, candidate in comparisons:
        for row in test_rows:
            scenario = row["scenario"]
            metric = row["metric"]
            if scenario not in EXPECTED_EVAL_SCENARIOS or metric not in QUALITY_DIRECTIONS:
                continue
            left = row["left_group"]
            right = row["right_group"]
            if (left, right) == (reference, candidate):
                delta = float(row["mean_paired_difference_right_minus_left"])
                ci_low = float(row["ci95_low"])
                ci_high = float(row["ci95_high"])
            elif (left, right) == (candidate, reference):
                delta = -float(row["mean_paired_difference_right_minus_left"])
                ci_low = -float(row["ci95_high"])
                ci_high = -float(row["ci95_low"])
            else:
                continue

            direction = 1.0 if QUALITY_DIRECTIONS[metric] == "higher" else -1.0
            favorable = direction * delta
            favorable_ci_low = min(direction * ci_low, direction * ci_high)
            favorable_ci_high = max(direction * ci_low, direction * ci_high)
            if favorable_ci_low > 0.0:
                status = "improvement"
            elif favorable_ci_high < 0.0:
                status = "regression"
            else:
                status = "inconclusive"
            evidence.append(
                {
                    "reference": reference,
                    "candidate": candidate,
                    "scenario": scenario,
                    "metric": metric,
                    "candidate_minus_reference": delta,
                    "favorable_effect": favorable,
                    "favorable_ci95_low": favorable_ci_low,
                    "favorable_ci95_high": favorable_ci_high,
                    "status": status,
                }
            )
    return evidence


def _evidence_verdict(evidence: Sequence[dict]) -> Tuple[str, dict]:
    counts = {
        status: sum(row["status"] == status for row in evidence)
        for status in ("improvement", "regression", "inconclusive")
    }
    if counts["improvement"] and not counts["regression"]:
        verdict = "supported"
    elif counts["regression"] and not counts["improvement"]:
        verdict = "not supported"
    elif counts["improvement"] and counts["regression"]:
        verdict = "mixed"
    else:
        verdict = "inconclusive"
    return verdict, counts


def generate_reports(
    run_root: Path, output_dir: Path, bootstrap_samples: int = 5000
) -> dict:
    rows = collect_rows(run_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "per_run_results.csv",
        rows,
        ("run", "group", "training_seed", "scenario"),
    )

    seed_rows = []
    for row in rows:
        summary = {
            "group": row.get("group", ""),
            "training_seed": row.get("training_seed", ""),
            "scenario": row.get("scenario", ""),
        }
        for metric in METRICS:
            if metric in row:
                summary[metric] = row[metric]
        seed_rows.append(summary)
    _write_csv(
        output_dir / "seed_summary.csv",
        seed_rows,
        ("group", "training_seed", "scenario"),
    )

    indexed = {}
    group_summary = []
    for row in rows:
        group = row.get("group", "")
        scenario = row.get("scenario", "")
        seed = int(row["training_seed"])
        for metric in METRICS:
            value = _float(row.get(metric))
            if value is not None:
                indexed[(group, scenario, metric, seed)] = value

    scenarios = sorted({key[1] for key in indexed})
    for group in GROUPS:
        for scenario in scenarios:
            for metric in METRICS:
                values = [
                    value
                    for (item_group, item_scenario, item_metric, _seed), value in indexed.items()
                    if (item_group, item_scenario, item_metric)
                    == (group, scenario, metric)
                ]
                if values:
                    group_summary.append(
                        {
                            "group": group,
                            "scenario": scenario,
                            "metric": metric,
                            **descriptive(values, bootstrap_samples),
                        }
                    )
    _write_csv(
        output_dir / "group_summary.csv",
        group_summary,
        ("group", "scenario", "metric", "n", "mean", "std", "median", "ci95_low", "ci95_high"),
    )

    paired_rows = []
    test_rows = []
    for left, right in COMPARISONS:
        for scenario in scenarios:
            for metric in METRICS:
                differences = []
                for seed in range(1, 6):
                    left_value = indexed.get((left, scenario, metric, seed))
                    right_value = indexed.get((right, scenario, metric, seed))
                    if left_value is None or right_value is None:
                        continue
                    difference = right_value - left_value
                    differences.append(difference)
                    paired_rows.append(
                        {
                            "left_group": left,
                            "right_group": right,
                            "scenario": scenario,
                            "metric": metric,
                            "training_seed": seed,
                            "left_value": left_value,
                            "right_value": right_value,
                            "paired_difference_right_minus_left": difference,
                        }
                    )
                if differences:
                    ci_low, ci_high = bootstrap_ci(
                        differences, bootstrap_samples
                    )
                    test_rows.append(
                        {
                            "left_group": left,
                            "right_group": right,
                            "scenario": scenario,
                            "metric": metric,
                            "n_pairs": len(differences),
                            "mean_paired_difference_right_minus_left": statistics.mean(differences),
                            "median_paired_difference_right_minus_left": statistics.median(differences),
                            "ci95_low": ci_low,
                            "ci95_high": ci_high,
                            "paired_permutation_pvalue_two_sided": exact_paired_permutation_pvalue(differences),
                            "paired_cohens_dz": paired_effect_size(differences),
                        }
                    )
    _write_csv(output_dir / "paired_comparisons.csv", paired_rows)
    _write_csv(output_dir / "statistical_tests.csv", test_rows)

    completed = {
        (row.get("group"), int(row.get("training_seed", 0)), row.get("scenario"))
        for row in rows
        if row.get("scenario") in EXPECTED_EVAL_SCENARIOS
    }
    complete = all(
        (group, seed, scenario) in completed
        for group in GROUPS
        for seed in range(1, 6)
        for scenario in EXPECTED_EVAL_SCENARIOS
    )
    report_lines = [
        "# Full reward-allocation experiment report",
        "",
        f"Complete 30-run evaluation set: **{'yes' if complete else 'no'}**.",
        "",
        "All uncertainty intervals use seed-level nonparametric bootstrap resampling. Statistical tests are exact two-sided paired sign-permutation tests; effect size is paired Cohen's dz.",
        "",
        "## Direct research questions",
        "",
    ]
    if not complete:
        report_lines.extend(
            [
                "The formal run set is incomplete, so none of the causal comparison questions is answered yet. This file will be regenerated after all 30 paired-seed runs and four formal scenarios finish.",
                "",
            ]
        )
    else:
        for question, comparisons, interpretation in QUESTION_SPECS:
            evidence = _direct_evidence(test_rows, comparisons)
            verdict, counts = _evidence_verdict(evidence)
            report_lines.extend(
                [
                    f"### {question}",
                    "",
                    f"**Answer: {verdict}.** {interpretation} Across prespecified task-metric/scenario rows, {counts['improvement']} show a 95% bootstrap-CI improvement, {counts['regression']} show a regression, and {counts['inconclusive']} are inconclusive.",
                    "",
                ]
            )

        zero_sum_evidence = _direct_evidence(
            test_rows, (("cooperative", "proposed_zero_sum"),)
        )
        improved = sorted(
            f"{row['scenario']} / {row['metric']}"
            for row in zero_sum_evidence
            if row["status"] == "improvement"
        )
        regressed = sorted(
            f"{row['scenario']} / {row['metric']}"
            for row in zero_sum_evidence
            if row["status"] == "regression"
        )
        report_lines.extend(
            [
                "### Which metrics did strict zero sum improve?",
                "",
                ", ".join(improved) if improved else "None resolved at the 95% seed-bootstrap CI level.",
                "",
                "### Which metrics did strict zero sum sacrifice?",
                "",
                ", ".join(regressed) if regressed else "None resolved at the 95% seed-bootstrap CI level.",
                "",
                "These direct answers use task metrics with explicit better/worse directions. Stance, swing, joint reward, and q-allocation diagnostics remain fully reported in the CSV tables but are not treated as interchangeable measures of control quality. With five paired seeds, the smallest attainable two-sided exact sign-permutation p-value is 0.0625; confidence intervals, effect sizes, and raw paired values must therefore be interpreted together.",
                "",
            ]
        )
    report_lines.extend(
        [
            "## Generated tables",
            "",
            "- `per_run_results.csv`: formal scenario and final-training rows.",
            "- `seed_summary.csv`: paired seed-level values.",
            "- `group_summary.csv`: mean, sample standard deviation, median, and 95% bootstrap CI.",
            "- `paired_comparisons.csv`: every matched-seed difference.",
            "- `statistical_tests.csv`: paired inference and effect size.",
            "",
        ]
    )
    (output_dir / "final_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    return {"rows": len(rows), "complete": complete, "tests": len(test_rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/reward_allocation_full"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()
    result = generate_reports(
        args.run_root.resolve(),
        args.output_dir.resolve(),
        max(args.bootstrap_samples, 100),
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
