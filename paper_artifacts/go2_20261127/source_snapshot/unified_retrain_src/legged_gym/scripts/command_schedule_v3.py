#!/usr/bin/env python3
"""Simulator-free command schedule and event accounting for command-change-v3."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


PROTOCOL_VERSION = "command-change-v3.0.0"
FORMAL_EVAL_STEPS = 1500
FORMAL_NUM_ENVS = 512
FORMAL_POLICY_DT_SECONDS = 0.02
FORMAL_DURATION_SECONDS = 30.0
FORMAL_EPISODE_CAP_STEPS = 1502
SWITCH_INTERVAL_STEPS = 50
EXPECTED_GLOBAL_SWITCH_COUNT = 29
EXPECTED_ENV_SWITCH_EVENT_COUNT = EXPECTED_GLOBAL_SWITCH_COUNT * FORMAL_NUM_ENVS
POST_SWITCH_WINDOW_STEPS = 25
SETTLING_ERROR_THRESHOLD = 0.15
# V2 declared settling at the first below-threshold sample.  Expressing this as
# one consecutive stable sample preserves that metric instead of silently
# introducing a new endpoint.
SETTLING_STABLE_STEPS = 1
DEFAULT_MIN_DELTA_XY = 0.60
FALLBACK_MIN_DELTA_FRACTION = 0.30
SEQUENCE_FIELDS = (
    "evaluation_seed",
    "switch_index",
    "switch_step",
    "switch_time_seconds",
    "old_command_x",
    "old_command_y",
    "old_command_yaw",
    "new_command_x",
    "new_command_y",
    "new_command_yaw",
    "delta_xy",
    "delta_full",
    "sequence_sha256",
)


def finite_float(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_write_csv(
    path: Path,
    fields: Sequence[str],
    rows: Iterable[Mapping[str, object]],
    delimiter: str = ",",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=delimiter)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: object) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Command:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class CommandTransition:
    evaluation_seed: int
    switch_index: int
    switch_step: int
    switch_time_seconds: float
    old_command_x: float
    old_command_y: float
    old_command_yaw: float
    new_command_x: float
    new_command_y: float
    new_command_yaw: float
    delta_xy: float
    delta_full: float
    sequence_sha256: str = ""

    @property
    def old_command(self) -> Command:
        return Command(self.old_command_x, self.old_command_y, self.old_command_yaw)

    @property
    def new_command(self) -> Command:
        return Command(self.new_command_x, self.new_command_y, self.new_command_yaw)


def normalize_ranges(
    ranges: Mapping[str, Sequence[object]],
) -> Dict[str, Tuple[float, float]]:
    result: Dict[str, Tuple[float, float]] = {}
    for name in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
        values = ranges.get(name)
        if values is None or len(values) != 2:
            raise ValueError(f"command range {name} must contain [low, high]")
        low = finite_float(values[0], f"{name}.low")
        high = finite_float(values[1], f"{name}.high")
        if high < low:
            raise ValueError(f"command range {name} is reversed")
        result[name] = (low, high)
    return result


def effective_min_delta_xy(
    ranges: Mapping[str, Sequence[object]],
    requested: float = DEFAULT_MIN_DELTA_XY,
) -> float:
    normalized = normalize_ranges(ranges)
    x_span = normalized["lin_vel_x"][1] - normalized["lin_vel_x"][0]
    y_span = normalized["lin_vel_y"][1] - normalized["lin_vel_y"][0]
    diagonal = math.hypot(x_span, y_span)
    if diagonal <= 0.0:
        raise ValueError("training XY command range cannot support command changes")
    requested = finite_float(requested, "requested minimum delta")
    return requested if diagonal + 1e-12 >= requested else FALLBACK_MIN_DELTA_FRACTION * diagonal


def command_delta(left: Command, right: Command) -> Tuple[float, float]:
    delta_xy = math.hypot(right.x - left.x, right.y - left.y)
    delta_full = math.sqrt(delta_xy * delta_xy + (right.yaw - left.yaw) ** 2)
    return delta_xy, delta_full


def _random_command(rng: random.Random, ranges: Mapping[str, Tuple[float, float]]) -> Command:
    return Command(
        rng.uniform(*ranges["lin_vel_x"]),
        rng.uniform(*ranges["lin_vel_y"]),
        rng.uniform(*ranges["ang_vel_yaw"]),
    )


def _farthest_legal_anchor(
    previous: Command, ranges: Mapping[str, Tuple[float, float]]
) -> Command:
    candidates = [
        Command(x, y, yaw)
        for x in ranges["lin_vel_x"]
        for y in ranges["lin_vel_y"]
        for yaw in ranges["ang_vel_yaw"]
    ]
    return max(candidates, key=lambda candidate: command_delta(previous, candidate)[1])


def _canonical_transition_payload(rows: Sequence[Mapping[str, object]]) -> bytes:
    integer_fields = {"evaluation_seed", "switch_index", "switch_step"}
    payload = []
    for row in rows:
        normalized = {}
        for key in SEQUENCE_FIELDS:
            if key == "sequence_sha256":
                continue
            normalized[key] = int(row[key]) if key in integer_fields else float(row[key])
        payload.append(normalized)
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sequence_sha256(rows: Sequence[Mapping[str, object]]) -> str:
    return hashlib.sha256(_canonical_transition_payload(rows)).hexdigest()


def generate_command_sequence(
    evaluation_seed: int,
    ranges: Mapping[str, Sequence[object]],
    requested_min_delta_xy: float = DEFAULT_MIN_DELTA_XY,
    max_rejections: int = 1000,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    normalized = normalize_ranges(ranges)
    minimum = effective_min_delta_xy(normalized, requested_min_delta_xy)
    rng = random.Random(int(evaluation_seed))
    commands = [_random_command(rng, normalized)]
    fallback_count = 0
    for _ in range(EXPECTED_GLOBAL_SWITCH_COUNT):
        candidate: Optional[Command] = None
        for _attempt in range(int(max_rejections)):
            trial = _random_command(rng, normalized)
            if command_delta(commands[-1], trial)[0] + 1e-12 >= minimum:
                candidate = trial
                break
        if candidate is None:
            candidate = _farthest_legal_anchor(commands[-1], normalized)
            fallback_count += 1
        if command_delta(commands[-1], candidate)[0] + 1e-12 < minimum:
            raise ValueError("training command range cannot realize the effective minimum delta")
        commands.append(candidate)

    rows: List[Dict[str, object]] = []
    for index in range(1, len(commands)):
        old = commands[index - 1]
        new = commands[index]
        delta_xy, delta_full = command_delta(old, new)
        rows.append(
            {
                "evaluation_seed": int(evaluation_seed),
                "switch_index": index,
                "switch_step": index * SWITCH_INTERVAL_STEPS,
                "switch_time_seconds": index * SWITCH_INTERVAL_STEPS * FORMAL_POLICY_DT_SECONDS,
                "old_command_x": old.x,
                "old_command_y": old.y,
                "old_command_yaw": old.yaw,
                "new_command_x": new.x,
                "new_command_y": new.y,
                "new_command_yaw": new.yaw,
                "delta_xy": delta_xy,
                "delta_full": delta_full,
            }
        )
    digest = sequence_sha256(rows)
    for row in rows:
        row["sequence_sha256"] = digest
    validate_command_sequence(rows, normalized, minimum)
    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "evaluation_seed": int(evaluation_seed),
        "training_command_ranges": {key: list(value) for key, value in normalized.items()},
        "requested_min_delta_xy": requested_min_delta_xy,
        "effective_min_delta_xy": minimum,
        "max_rejections_per_switch": int(max_rejections),
        "fallback_count": fallback_count,
        "scheduled_global_switch_count": EXPECTED_GLOBAL_SWITCH_COUNT,
        "scheduled_env_switch_event_count": EXPECTED_ENV_SWITCH_EVENT_COUNT,
        "sequence_sha256": digest,
    }
    return rows, metadata


def validate_command_sequence(
    rows: Sequence[Mapping[str, object]],
    ranges: Mapping[str, Sequence[object]],
    min_delta_xy: float,
) -> str:
    normalized = normalize_ranges(ranges)
    if len(rows) != EXPECTED_GLOBAL_SWITCH_COUNT:
        raise ValueError(f"sequence has {len(rows)} switches, expected 29")
    expected_digest = sequence_sha256(rows)
    seen_steps = set()
    previous_new: Optional[Command] = None
    for expected_index, row in enumerate(rows, 1):
        index = int(row["switch_index"])
        step = int(row["switch_step"])
        if index != expected_index or step != expected_index * SWITCH_INTERVAL_STEPS:
            raise ValueError("sequence switch indices/steps are not the formal 50-step schedule")
        if step in seen_steps:
            raise ValueError("duplicate switch step")
        seen_steps.add(step)
        old = Command(
            finite_float(row["old_command_x"], "old_command_x"),
            finite_float(row["old_command_y"], "old_command_y"),
            finite_float(row["old_command_yaw"], "old_command_yaw"),
        )
        new = Command(
            finite_float(row["new_command_x"], "new_command_x"),
            finite_float(row["new_command_y"], "new_command_y"),
            finite_float(row["new_command_yaw"], "new_command_yaw"),
        )
        if previous_new is not None and old != previous_new:
            raise ValueError("sequence transitions are not contiguous")
        previous_new = new
        for command in (old, new):
            for value, name in ((command.x, "lin_vel_x"), (command.y, "lin_vel_y"), (command.yaw, "ang_vel_yaw")):
                low, high = normalized[name]
                if value < low - 1e-12 or value > high + 1e-12:
                    raise ValueError(f"{name}={value} is outside training range [{low}, {high}]")
        delta_xy, delta_full = command_delta(old, new)
        if delta_xy + 1e-12 < float(min_delta_xy):
            raise ValueError(f"switch {index} delta_xy={delta_xy} is below {min_delta_xy}")
        if not math.isclose(delta_xy, finite_float(row["delta_xy"], "delta_xy"), abs_tol=1e-12):
            raise ValueError("stored delta_xy mismatch")
        if not math.isclose(delta_full, finite_float(row["delta_full"], "delta_full"), abs_tol=1e-12):
            raise ValueError("stored delta_full mismatch")
        if row.get("sequence_sha256") not in (None, "", expected_digest):
            raise ValueError("sequence SHA256 mismatch")
    return expected_digest


def write_command_sequence(
    csv_path: Path,
    manifest_path: Path,
    evaluation_seed: int,
    ranges: Mapping[str, Sequence[object]],
) -> Dict[str, object]:
    rows, metadata = generate_command_sequence(evaluation_seed, ranges)
    atomic_write_csv(csv_path, SEQUENCE_FIELDS, rows)
    metadata = dict(metadata)
    metadata["sequence_csv_path"] = str(csv_path.resolve())
    metadata["sequence_file_sha256"] = sha256_file(csv_path)
    atomic_write_json(manifest_path, metadata)
    return metadata


def load_command_sequence(
    csv_path: Path,
    manifest_path: Path,
) -> Tuple[List[CommandTransition], Dict[str, object]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("command sequence protocol mismatch")
    if sha256_file(csv_path) != manifest.get("sequence_file_sha256"):
        raise ValueError("command sequence file SHA256 mismatch")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SEQUENCE_FIELDS:
            raise ValueError("command sequence CSV schema mismatch")
        raw_rows = list(reader)
    digest = validate_command_sequence(
        raw_rows,
        manifest["training_command_ranges"],
        float(manifest["effective_min_delta_xy"]),
    )
    if digest != manifest.get("sequence_sha256"):
        raise ValueError("canonical sequence SHA256 mismatch")
    transitions = []
    for row in raw_rows:
        values = {
            "evaluation_seed": int(row["evaluation_seed"]),
            "switch_index": int(row["switch_index"]),
            "switch_step": int(row["switch_step"]),
            "switch_time_seconds": float(row["switch_time_seconds"]),
            **{
                key: float(row[key])
                for key in SEQUENCE_FIELDS
                if key not in {"evaluation_seed", "switch_index", "switch_step", "switch_time_seconds", "sequence_sha256"}
            },
            "sequence_sha256": row["sequence_sha256"],
        }
        transitions.append(CommandTransition(**values))
    return transitions, manifest


class EpisodeEventTrackerV3:
    """Episode accounting with initialization reset suppression and censoring."""

    FIELDS = (
        "group", "training_seed", "evaluation_seed", "scenario", "environment_id",
        "episode_id", "start_step", "end_step", "episode_length_steps", "outcome",
        "is_censored", "checkpoint_path", "checkpoint_sha256", "protocol_version",
    )

    def __init__(self, num_envs: int, metadata: Mapping[str, object]):
        self.num_envs = int(num_envs)
        self.metadata = dict(metadata)
        self.lengths = [0] * self.num_envs
        self.starts = [1] * self.num_envs
        self.sequences = [0] * self.num_envs
        self.rows: List[Dict[str, object]] = []
        self.initial_reset_suppressed_count = 0
        self.fall_event_count = 0
        self.time_limit_event_count = 0
        self.valid_episode_count = 0
        self.censored_episode_count = 0
        self.first_fall_step: Optional[int] = None
        self.finalized = False

    def suppress_initial_resets(self, reset_flags: Sequence[object]) -> int:
        if len(reset_flags) != self.num_envs:
            raise ValueError("initial reset flag length mismatch")
        self.initial_reset_suppressed_count = sum(bool(value) for value in reset_flags)
        return self.initial_reset_suppressed_count

    def _append(self, env_id: int, step: int, outcome: str, censored: bool) -> None:
        if self.lengths[env_id] <= 0:
            return
        self.rows.append(
            {
                **self.metadata,
                "environment_id": env_id,
                "episode_id": f"{env_id}:{self.sequences[env_id]}",
                "start_step": self.starts[env_id],
                "end_step": int(step),
                "episode_length_steps": self.lengths[env_id],
                "outcome": outcome,
                "is_censored": int(censored),
                "protocol_version": PROTOCOL_VERSION,
            }
        )
        self.sequences[env_id] += 1

    def record_policy_step(
        self, step: int, done_flags: Sequence[object], timeout_flags: Sequence[object]
    ) -> None:
        if self.finalized:
            raise RuntimeError("episode tracker already finalized")
        if len(done_flags) != self.num_envs or len(timeout_flags) != self.num_envs:
            raise ValueError("episode flag length mismatch")
        for env_id, (done, timeout) in enumerate(zip(done_flags, timeout_flags)):
            done, timeout = bool(done), bool(timeout)
            if timeout and not done:
                raise ValueError("timeout without done")
            self.lengths[env_id] += 1
            if not done:
                continue
            if timeout:
                outcome = "time_limit"
                self.time_limit_event_count += 1
            else:
                outcome = "fall"
                self.fall_event_count += 1
                if self.first_fall_step is None:
                    self.first_fall_step = int(step)
            self._append(env_id, step, outcome, False)
            self.valid_episode_count += 1
            self.lengths[env_id] = 0
            self.starts[env_id] = int(step) + 1

    def finalize(self, horizon_step: int) -> Dict[str, object]:
        if not self.finalized:
            for env_id, length in enumerate(self.lengths):
                if length > 0:
                    self._append(env_id, horizon_step, "right_censored", True)
                    self.censored_episode_count += 1
            self.finalized = True
        count = self.valid_episode_count + self.censored_episode_count
        return {
            "initial_reset_suppressed_count": self.initial_reset_suppressed_count,
            "valid_episode_count": self.valid_episode_count,
            "episode_count": count,
            "fall_event_count": self.fall_event_count,
            "time_limit_event_count": self.time_limit_event_count,
            "censored_episode_count": self.censored_episode_count,
            "falls_per_100_episodes": 100.0 * self.fall_event_count / count if count else 0.0,
            "survival_rate_at_1500": (
                (self.time_limit_event_count + self.censored_episode_count) / count if count else 1.0
            ),
            "first_fall_time_steps": self.first_fall_step or int(horizon_step),
            "first_fall_observed": int(self.first_fall_step is not None),
            "mean_episode_length": (
                statistics.mean(float(row["episode_length_steps"]) for row in self.rows)
                if self.rows else 0.0
            ),
        }


class SwitchEventTracker:
    """One terminal row for every scheduler-created environment/switch event."""

    FIELDS = (
        "group", "training_seed", "evaluation_seed", "scenario", "environment_id",
        "switch_event_id", "switch_index", "switch_step", "switch_time_seconds",
        "old_command_x", "old_command_y", "old_command_yaw", "new_command_x",
        "new_command_y", "new_command_yaw", "delta_xy", "delta_full",
        "tracking_error_before", "tracking_error_post_window_mean",
        "tracking_error_post_window_peak", "post_window_sample_count", "settled",
        "settling_time_steps", "settling_time_seconds", "censored", "outcome",
        "exclusion_reason", "fall_during_window", "reset_during_window",
        "checkpoint_path", "checkpoint_sha256", "command_sequence_sha256",
        "protocol_version",
    )

    def __init__(
        self,
        num_envs: int,
        policy_dt: float,
        metadata: Mapping[str, object],
        post_window_steps: int = POST_SWITCH_WINDOW_STEPS,
        settling_threshold: float = SETTLING_ERROR_THRESHOLD,
        stable_steps: int = SETTLING_STABLE_STEPS,
    ):
        self.num_envs = int(num_envs)
        self.policy_dt = finite_float(policy_dt, "policy_dt")
        self.metadata = dict(metadata)
        self.post_window_steps = int(post_window_steps)
        self.settling_threshold = finite_float(settling_threshold, "settling threshold")
        self.stable_steps = int(stable_steps)
        if self.num_envs <= 0 or self.post_window_steps <= 0 or self.stable_steps <= 0:
            raise ValueError("tracker sizes must be positive")
        self.active: List[Optional[Dict[str, object]]] = [None] * self.num_envs
        self.rows: List[Dict[str, object]] = []
        self.scheduled_global_switch_count = 0
        self.scheduled_env_switch_event_count = 0

    def _close(self, env_id: int, end_step: int, outcome: str, reason: str = "") -> None:
        event = self.active[env_id]
        if event is None:
            return
        samples = list(event["post_samples"])
        row = {
            **self.metadata,
            **{key: event[key] for key in (
                "environment_id", "switch_event_id", "switch_index", "switch_step",
                "switch_time_seconds", "old_command_x", "old_command_y", "old_command_yaw",
                "new_command_x", "new_command_y", "new_command_yaw", "delta_xy",
                "delta_full", "tracking_error_before",
            )},
            "tracking_error_post_window_mean": statistics.mean(samples) if samples else None,
            "tracking_error_post_window_peak": max(samples) if samples else None,
            "post_window_sample_count": len(samples),
            "settled": int(bool(event["settled"])),
            "settling_time_steps": event["settling_time_steps"],
            "settling_time_seconds": (
                int(event["settling_time_steps"]) * self.policy_dt
                if event["settling_time_steps"] is not None else None
            ),
            "censored": int(outcome == "censored"),
            "outcome": outcome,
            "exclusion_reason": reason,
            "fall_during_window": int(bool(event["fall_during_window"])),
            "reset_during_window": int(bool(event["reset_during_window"])),
            "protocol_version": PROTOCOL_VERSION,
        }
        for name, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"nonfinite switch event field {name}")
        self.rows.append(row)
        self.active[env_id] = None

    def start_switch(
        self,
        transition: CommandTransition,
        tracking_error_before: Sequence[object],
    ) -> None:
        if len(tracking_error_before) != self.num_envs:
            raise ValueError("tracking_error_before length mismatch")
        for env_id, event in enumerate(self.active):
            if event is not None:
                if event["settled"]:
                    self._close(env_id, transition.switch_step - 1, "success")
                else:
                    self._close(
                        env_id,
                        transition.switch_step - 1,
                        "censored",
                        "next_switch_before_settled",
                    )
        self.scheduled_global_switch_count += 1
        for env_id, before in enumerate(tracking_error_before):
            self.active[env_id] = {
                "environment_id": env_id,
                "switch_event_id": (
                    f"{self.metadata.get('group')}:{self.metadata.get('training_seed')}:"
                    f"{transition.switch_index}:{env_id}"
                ),
                **asdict(transition),
                "tracking_error_before": finite_float(before, "tracking_error_before"),
                "post_samples": [],
                "settled": False,
                "stable_run": 0,
                "settling_time_steps": None,
                "fall_during_window": False,
                "reset_during_window": False,
            }
            self.scheduled_env_switch_event_count += 1

    def observe(
        self,
        policy_step: int,
        tracking_errors: Sequence[object],
        done_flags: Sequence[object],
        timeout_flags: Sequence[object],
    ) -> None:
        if not (
            len(tracking_errors) == len(done_flags) == len(timeout_flags) == self.num_envs
        ):
            raise ValueError("switch observation length mismatch")
        for env_id, active in enumerate(list(self.active)):
            if active is None:
                continue
            error = finite_float(tracking_errors[env_id], "tracking error")
            done, timeout = bool(done_flags[env_id]), bool(timeout_flags[env_id])
            if len(active["post_samples"]) < self.post_window_steps:
                active["post_samples"].append(error)
            if done:
                active["fall_during_window"] = not timeout
                active["reset_during_window"] = True
                self._close(
                    env_id,
                    policy_step,
                    "excluded",
                    "fall" if not timeout else "time_limit_reset",
                )
                continue
            if not active["settled"]:
                active["stable_run"] = (
                    int(active["stable_run"]) + 1
                    if error < self.settling_threshold else 0
                )
                if int(active["stable_run"]) >= self.stable_steps:
                    active["settled"] = True
                    active["settling_time_steps"] = max(
                        int(policy_step) - int(active["switch_step"]), 1
                    )

    def finalize(self, horizon_step: int) -> Dict[str, object]:
        for env_id, active in enumerate(list(self.active)):
            if active is None:
                continue
            if active["settled"]:
                self._close(env_id, horizon_step, "success")
            else:
                self._close(env_id, horizon_step, "censored", "evaluation_horizon")
        successes = [row for row in self.rows if row["outcome"] == "success"]
        censored = [row for row in self.rows if row["outcome"] == "censored"]
        excluded = [row for row in self.rows if row["outcome"] == "excluded"]
        if len(self.rows) != self.scheduled_env_switch_event_count:
            raise AssertionError("not every scheduled switch event has one terminal row")
        if len({row["switch_event_id"] for row in self.rows}) != len(self.rows):
            raise AssertionError("switch_event_id is not unique")
        post_values = [
            float(row["tracking_error_post_window_mean"])
            for row in self.rows
            if row["tracking_error_post_window_mean"] is not None
        ]
        peak_values = [
            float(row["tracking_error_post_window_peak"])
            for row in self.rows
            if row["tracking_error_post_window_peak"] is not None
        ]
        settling_values = [float(row["settling_time_seconds"]) for row in successes]
        return {
            "scheduled_global_switch_count": self.scheduled_global_switch_count,
            "scheduled_env_switch_event_count": self.scheduled_env_switch_event_count,
            "command_switch_count": self.scheduled_env_switch_event_count,
            "eligible_switch_event_count": len(successes) + len(censored),
            "excluded_switch_event_count": len(excluded),
            "settling_success_count": len(successes),
            "settling_censored_count": len(censored),
            "settling_excluded_count": len(excluded),
            "post_switch_valid_event_count": len(post_values),
            "post_switch_tracking_error": statistics.mean(post_values) if post_values else None,
            "post_switch_peak_error": statistics.mean(peak_values) if peak_values else None,
            "settling_time": statistics.mean(settling_values) if settling_values else None,
            "settling_time_success_median_seconds": (
                statistics.median(settling_values) if settling_values else None
            ),
        }


def validate_switch_summary(summary: Mapping[str, object]) -> None:
    """Fail closed on scientifically unusable scheduler/metric summaries."""

    if int(summary.get("scheduled_global_switch_count", 0)) != EXPECTED_GLOBAL_SWITCH_COUNT:
        raise ValueError("formal result must contain exactly 29 global switches")
    if int(summary.get("scheduled_env_switch_event_count", 0)) != EXPECTED_ENV_SWITCH_EVENT_COUNT:
        raise ValueError("formal result must contain exactly 14848 environment switch events")
    if int(summary.get("command_switch_count", 0)) <= 0:
        raise ValueError("command_switch_count cannot be zero")
    partition = sum(
        int(summary.get(name, 0))
        for name in ("settling_success_count", "settling_censored_count", "settling_excluded_count")
    )
    if partition != EXPECTED_ENV_SWITCH_EVENT_COUNT:
        raise ValueError("settling outcomes do not partition scheduled events")
    if int(summary.get("post_switch_valid_event_count", 0)) <= 0:
        raise ValueError("formal post-switch output has no valid events")
    if summary.get("post_switch_tracking_error") is None:
        raise ValueError("formal post-switch tracking endpoint is undefined")
    for name, value in summary.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"nonfinite switch summary field {name}")
