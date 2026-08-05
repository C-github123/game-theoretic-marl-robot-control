#!/usr/bin/env python3
"""Recompute convergence and grouped statistics from user-supplied CSV files.

The utility intentionally ships without experiment outputs.  It can inspect a
tuning summary, compare alternative error-bar conventions, or recompute paired
nominal reward/T90 statistics from scalar histories.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


DEFAULT_REWARD_TAG = "MAPPO/Train/mean_joint_episode_reward"


def finite_float(value: object) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def descriptive_statistics(values: Sequence[float]) -> Dict[str, float]:
    """Return common three-run summary conventions without choosing one."""
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        raise ValueError("at least one finite value is required")
    sample_sd = statistics.stdev(finite) if len(finite) > 1 else 0.0
    population_sd = statistics.pstdev(finite) if len(finite) > 1 else 0.0
    return {
        "count": len(finite),
        "mean": statistics.mean(finite),
        "sample_sd": sample_sd,
        "population_sd": population_sd,
        "sample_se": sample_sd / math.sqrt(len(finite)),
        "population_se": population_sd / math.sqrt(len(finite)),
        "minimum": min(finite),
        "maximum": max(finite),
    }


def with_one_decimal_display(stats: Mapping[str, float]) -> Dict[str, object]:
    """Attach the exact one-decimal display Python would use for each value."""
    output: Dict[str, object] = dict(stats)
    output["display_one_decimal"] = {
        key: format(value, ".1f")
        for key, value in stats.items()
        if key != "count"
    }
    return output


def read_filtered_column(
    path: Path, column: str, filters: Mapping[str, str]
) -> List[float]:
    values: List[float] = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if any(row.get(key) != expected for key, expected in filters.items()):
                continue
            value = finite_float(row.get(column))
            if value is not None:
                values.append(value)
    return values


def parse_filters(items: Iterable[str]) -> Dict[str, str]:
    filters: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError("filters must use COLUMN=VALUE: {!r}".format(item))
        key, value = item.split("=", 1)
        if not key:
            raise ValueError("filter column cannot be empty")
        filters[key] = value
    return filters


def read_scalar_series(
    path: Path, tag: str = DEFAULT_REWARD_TAG
) -> List[Tuple[int, float]]:
    series: List[Tuple[int, float]] = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("tag") != tag:
                continue
            value = finite_float(row.get("value"))
            step = finite_float(row.get("iteration"))
            if value is not None and step is not None:
                series.append((int(step), value))
    series.sort(key=lambda item: item[0])
    if not series:
        raise ValueError("no scalar values for {!r} in {}".format(tag, path))
    return series


def final_mean(series: Sequence[Tuple[int, float]], window: int) -> float:
    if window < 1:
        raise ValueError("final window must be positive")
    values = [value for _, value in series[-window:]]
    return statistics.mean(values)


def rolling_mean(values: Sequence[float], window: int) -> List[float]:
    if window < 1:
        raise ValueError("smoothing window must be positive")
    queue: deque = deque()
    total = 0.0
    output: List[float] = []
    for value in values:
        queue.append(value)
        total += value
        if len(queue) > window:
            total -= queue.popleft()
        output.append(total / len(queue))
    return output


def t90(
    series: Sequence[Tuple[int, float]],
    target: float,
    smooth_window: int = 1,
    sustain: int = 1,
) -> Optional[int]:
    """Return the first 0-based step crossing 90% of target.

    ``sustain`` returns the first step of the first consecutive run whose
    length reaches the requested value.
    """
    if sustain < 1:
        raise ValueError("sustain must be positive")
    steps = [step for step, _ in series]
    values = rolling_mean([value for _, value in series], smooth_window)
    threshold = 0.9 * target
    consecutive = 0
    for index, value in enumerate(values):
        consecutive = consecutive + 1 if value >= threshold else 0
        if consecutive >= sustain:
            return steps[index - sustain + 1]
    return None


def parse_pair(spec: str) -> Tuple[str, Path, Path]:
    parts = spec.split(",", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError("pairs must use SEED,BASELINE_CSV,OURS_CSV")
    return parts[0], Path(parts[1]), Path(parts[2])


def recompute_nominal(
    pair_specs: Sequence[str],
    tag: str,
    final_window: int,
    smooth_window: int,
    sustain: int,
) -> Dict[str, object]:
    per_seed: List[Dict[str, object]] = []
    ratios: List[float] = []
    baseline_t90: List[float] = []
    ours_own_t90: List[float] = []
    ours_baseline_t90: List[float] = []

    for spec in pair_specs:
        seed, baseline_path, ours_path = parse_pair(spec)
        baseline = read_scalar_series(baseline_path, tag)
        ours = read_scalar_series(ours_path, tag)
        baseline_final = final_mean(baseline, final_window)
        ours_final = final_mean(ours, final_window)
        ratio = ours_final / baseline_final
        baseline_crossing = t90(baseline, baseline_final, smooth_window, sustain)
        ours_own_crossing = t90(ours, ours_final, smooth_window, sustain)
        ours_baseline_crossing = t90(ours, baseline_final, smooth_window, sustain)
        if None in (baseline_crossing, ours_own_crossing, ours_baseline_crossing):
            raise ValueError("a T90 threshold was not reached for seed {}".format(seed))
        ratios.append(ratio)
        baseline_t90.append(float(baseline_crossing))
        ours_own_t90.append(float(ours_own_crossing))
        ours_baseline_t90.append(float(ours_baseline_crossing))
        per_seed.append(
            {
                "seed": seed,
                "baseline_final": baseline_final,
                "ours_final": ours_final,
                "reward_ratio": ratio,
                "baseline_t90": baseline_crossing,
                "ours_own_asymptote_t90": ours_own_crossing,
                "ours_baseline_target_t90": ours_baseline_crossing,
            }
        )

    return {
        "tag": tag,
        "final_window": final_window,
        "smooth_window": smooth_window,
        "sustain": sustain,
        "per_seed": per_seed,
        "reward_ratio": with_one_decimal_display(descriptive_statistics(ratios)),
        "baseline_t90": with_one_decimal_display(descriptive_statistics(baseline_t90)),
        "ours_own_asymptote_t90": with_one_decimal_display(
            descriptive_statistics(ours_own_t90)
        ),
        "ours_baseline_target_t90": with_one_decimal_display(
            descriptive_statistics(ours_baseline_t90)
        ),
    }


def emit(payload: Mapping[str, object], output: Optional[Path]) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    if output is None:
        print(serialized)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    tuning = subparsers.add_parser(
        "tuning-t90", help="summarize finite T90 values in a tuning summary"
    )
    tuning.add_argument("summary", type=Path)
    tuning.add_argument("--column", default="T90_vs_baseline")
    tuning.add_argument("--output", type=Path)

    grouped = subparsers.add_parser(
        "group-stats", help="compare error-bar conventions for one filtered CSV column"
    )
    grouped.add_argument("csv_path", type=Path)
    grouped.add_argument("column")
    grouped.add_argument("--where", action="append", default=[], metavar="COLUMN=VALUE")
    grouped.add_argument("--output", type=Path)

    nominal = subparsers.add_parser(
        "nominal", help="recompute paired reward ratios and T90 from scalar histories"
    )
    nominal.add_argument(
        "--pair",
        action="append",
        required=True,
        metavar="SEED,BASELINE_CSV,OURS_CSV",
    )
    nominal.add_argument("--tag", default=DEFAULT_REWARD_TAG)
    nominal.add_argument("--final-window", type=int, default=300)
    nominal.add_argument("--smooth-window", type=int, default=1)
    nominal.add_argument("--sustain", type=int, default=1)
    nominal.add_argument("--output", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "tuning-t90":
        values = read_filtered_column(args.summary, args.column, {})
        payload = with_one_decimal_display(descriptive_statistics(values))
        emit(payload, args.output)
        return 0
    if args.command == "group-stats":
        filters = parse_filters(args.where)
        values = read_filtered_column(args.csv_path, args.column, filters)
        payload = {
            "column": args.column,
            "filters": filters,
            "statistics": with_one_decimal_display(descriptive_statistics(values)),
        }
        emit(payload, args.output)
        return 0
    if args.command == "nominal":
        payload = recompute_nominal(
            args.pair,
            args.tag,
            args.final_window,
            args.smooth_window,
            args.sustain,
        )
        emit(payload, args.output)
        return 0
    raise AssertionError("unreachable command")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        raise SystemExit(2)
