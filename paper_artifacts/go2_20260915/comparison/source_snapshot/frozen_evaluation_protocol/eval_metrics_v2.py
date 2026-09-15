#!/usr/bin/env python3
"""Pure, simulator-free metric primitives for formal evaluation-v2.

This module is intentionally imported only by the v2 evaluator, aggregator,
and offline tests.  Training and evaluation-v1 do not import it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence


PROTOCOL_VERSION = "reward-allocation-evaluation-v2.0.0"
FORMAL_EVAL_STEPS = 1500
FORMAL_NUM_ENVS = 512
FORMAL_DURATION_SECONDS = 30.0
FORMAL_POLICY_DT_SECONDS = 0.02
FORMAL_EPISODE_CAP_SECONDS = 30.02
FORMAL_EPISODE_CAP_STEPS = 1502
EVALUATION_SEEDS = (1,)

GROUP_COEFFICIENTS = {
    "cooperative": (0.0, 0.0),
    "same_sign": (1.0, 1.0),
    "one_sided": (2.0, 0.0),
    "asymmetric_non_zero_sum": (4.0 / 3.0, -2.0 / 3.0),
    "proposed_zero_sum": (1.0, -1.0),
    "reversed_zero_sum": (-1.0, 1.0),
}
TRAINING_SEEDS = (1, 2, 3, 4, 5)
SCENARIOS = ("nominal", "low_friction", "push_disturbance", "command_change")


METRIC_DEFINITIONS = {
    "velocity_tracking_error": {
        "definition": "Mean over policy steps and environments of ||command_xy - base_velocity_xy||_2.",
        "unit": "m/s",
        "direction": "lower",
        "aggregation": "environment-step mean, then training-seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly; includes all observed environment-steps",
    },
    "foot_slip": {
        "definition": "Mean planar world-frame foot speed over feet in the stance mask.",
        "unit": "m/s",
        "direction": "lower",
        "aggregation": "stance-foot mean per environment-step, then seed summary",
        "conditional": "conditioned on stance feet",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "pitch_rms": {
        "definition": "sqrt(mean(projected_gravity_x^2)); a dimensionless sin(pitch)-like proxy.",
        "unit": "dimensionless",
        "direction": "lower",
        "aggregation": "environment-step RMS, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "fall_rate_per_env_step": {
        "definition": "fall_event_count divided by num_envs * horizon_steps.",
        "unit": "falls per environment-policy-step",
        "direction": "lower",
        "aggregation": "scenario event count, then seed summary",
        "conditional": "no",
        "censoring": "surviving episodes remain right-censored",
        "episode_cap": "time-limit events are excluded from falls",
    },
    "mean_episode_length": {
        "definition": "Mean observed episode exposure over valid completed and right-censored episode records.",
        "unit": "policy steps",
        "direction": "higher",
        "aggregation": "episode records, then training-seed summary",
        "conditional": "no",
        "censoring": "includes observed length of right-censored episodes",
        "episode_cap": "yes; v2 records the actual cap",
    },
    "recovery_success_rate": {
        "definition": "success events divided by success + failure; censored events are excluded from the denominator.",
        "unit": "fraction",
        "direction": "higher",
        "aggregation": "event-level within scenario, then training-seed summary",
        "conditional": "conditioned on resolved recovery events",
        "censoring": "active events at horizon are reported separately",
        "episode_cap": "only through available observation window",
    },
    "recovery_time_success_mean_seconds": {
        "definition": "Mean elapsed time from push to recovery threshold among success events only.",
        "unit": "seconds",
        "direction": "lower",
        "aggregation": "successful event mean, then training-seed summary",
        "conditional": "yes, success only",
        "censoring": "failures and censored events excluded",
        "episode_cap": "only through recovery observation window",
    },
    "recovery_time_success_median_seconds": {
        "definition": "Median elapsed time from push to recovery threshold among success events only.",
        "unit": "seconds",
        "direction": "lower",
        "aggregation": "successful event median, then training-seed summary",
        "conditional": "yes, success only",
        "censoring": "failures and censored events excluded",
        "episode_cap": "only through recovery observation window",
    },
    "post_switch_tracking_error": {
        "definition": "Mean XY tracking error during the first 0.5 s after each command switch.",
        "unit": "m/s",
        "direction": "lower",
        "aggregation": "switch-window environment-step mean, then seed summary",
        "conditional": "command_change scenario only",
        "censoring": "unfinished final switch window uses observed samples",
        "episode_cap": "final window can be horizon-censored",
    },
    "settling_time": {
        "definition": "Time after command switch until XY error < 0.15 m/s, capped at 1.0 s.",
        "unit": "seconds",
        "direction": "lower",
        "aggregation": "switch-event mean, then training-seed summary",
        "conditional": "command_change scenario only",
        "censoring": "unsettled events use the documented 1.0 s cap",
        "episode_cap": "final event can be horizon-censored at the cap",
    },
    "first_fall_time_seconds": {
        "definition": "Earliest real non-time-limit fall across environments; horizon duration if unobserved.",
        "unit": "seconds",
        "direction": "higher",
        "aggregation": "scenario-level censored time, then seed summary",
        "conditional": "paired with first_fall_observed",
        "censoring": "right-censored at 30 s when no fall is observed",
        "episode_cap": "fall excludes time-limit termination",
    },
    "survival_rate_at_1500": {
        "definition": "(time-limit + right-censored episode records) / all valid episode records.",
        "unit": "fraction",
        "direction": "higher",
        "aggregation": "episode-event fraction, then seed summary",
        "conditional": "no",
        "censoring": "right-censored survivors count as survived the observed horizon",
        "episode_cap": "yes; actual cap is recorded and exceeds the horizon",
    },
    "falls_per_100_episodes": {
        "definition": "100 * fall_event_count / episode_count, including right-censored episode records in episode_count.",
        "unit": "falls per 100 observed episodes",
        "direction": "lower",
        "aggregation": "episode-event ratio, then seed summary",
        "conditional": "no",
        "censoring": "right-censored episodes remain in denominator",
        "episode_cap": "time-limit events are not falls",
    },
    "stance_reward": {
        "definition": "Mean per-step stance-agent reward over environments and horizon.",
        "unit": "reward units per policy step",
        "direction": "higher",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "swing_reward": {
        "definition": "Mean per-step swing-agent reward over environments and horizon.",
        "unit": "reward units per policy step",
        "direction": "higher",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "joint_reward": {
        "definition": "Mean of stance and swing rewards over environments and horizon.",
        "unit": "reward units per policy step",
        "direction": "higher",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "raw_q_mean": {
        "definition": "Mean scheduled q_t before clipping over environments and policy steps.",
        "unit": "reward units per policy step",
        "direction": "descriptive",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "raw_q_abs_mean": {
        "definition": "Mean absolute scheduled q_t before clipping.",
        "unit": "reward units per policy step",
        "direction": "descriptive",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "clipped_q_mean": {
        "definition": "Mean q_t after clipping over environments and policy steps.",
        "unit": "reward units per policy step",
        "direction": "descriptive",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "clipped_q_abs_mean": {
        "definition": "Mean absolute q_t after clipping.",
        "unit": "reward units per policy step",
        "direction": "descriptive",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "q_clip_fraction": {
        "definition": "Fraction of environment-steps whose scheduled q_t reaches the clip boundary.",
        "unit": "fraction",
        "direction": "lower",
        "aggregation": "environment-step fraction, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "allocated_q_sum_mean": {
        "definition": "Mean of (a+b)*q_t after clipping.",
        "unit": "reward units per policy step",
        "direction": "descriptive",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "allocated_q_sum_abs_mean": {
        "definition": "Mean absolute value of (a+b)*q_t after clipping.",
        "unit": "reward units per policy step",
        "direction": "descriptive",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
    "allocated_q_l1_mean": {
        "definition": "Mean of |a*q_t| + |b*q_t| after clipping.",
        "unit": "reward units per policy step",
        "direction": "descriptive",
        "aggregation": "environment-step mean, then seed summary",
        "conditional": "no",
        "censoring": "none",
        "episode_cap": "not directly",
    },
}

# Event counts and v2-specific conditional endpoints are included explicitly so
# every formal result column has an auditable definition in the generated
# metric_definitions.md file.
METRIC_DEFINITIONS.update(
    {
        "episode_count": {
            "definition": "valid_episode_count + censored_episode_count; initialization resets are excluded.",
            "unit": "episode records",
            "direction": "descriptive",
            "aggregation": "scenario count, then seed summary",
            "conditional": "no",
            "censoring": "includes right-censored records",
            "episode_cap": "yes",
        },
        "fall_event_count": {
            "definition": "Number of done events not marked by time_out_buf after at least one measured policy action.",
            "unit": "fall events",
            "direction": "lower",
            "aggregation": "scenario count, then seed summary",
            "conditional": "no",
            "censoring": "active horizon-end episodes do not count as falls",
            "episode_cap": "time-limit events are excluded",
        },
        "first_fall_time_steps": {
            "definition": "One-based measured policy step of the earliest real fall; 1500 if no fall is observed.",
            "unit": "policy steps",
            "direction": "higher",
            "aggregation": "scenario-level censored time, then seed summary",
            "conditional": "paired with first_fall_observed",
            "censoring": "right-censored at step 1500",
            "episode_cap": "fall excludes time-limit termination",
        },
        "time_limit_event_count": {
            "definition": "Number of done events for which time_out_buf is true.",
            "unit": "time-limit events",
            "direction": "descriptive",
            "aggregation": "scenario count, then seed summary",
            "conditional": "no",
            "censoring": "distinct from horizon right-censoring",
            "episode_cap": "directly determined by the cap",
        },
        "censored_episode_count": {
            "definition": "Number of active episodes with measured exposure remaining at the 1500-step horizon.",
            "unit": "right-censored episode records",
            "direction": "descriptive",
            "aggregation": "scenario count, then seed summary",
            "conditional": "no",
            "censoring": "this is the explicit censoring count",
            "episode_cap": "yes",
        },
        "recovery_attempt_count": {
            "definition": "Number of unique push/environment event_ids created.",
            "unit": "recovery events",
            "direction": "descriptive",
            "aggregation": "scenario count, then seed summary",
            "conditional": "push_disturbance scenario only",
            "censoring": "equals success + failure + censored",
            "episode_cap": "only through observed event exposure",
        },
        "recovery_success_count": {
            "definition": "Number of recovery event_ids closed once by meeting both tracking and pitch thresholds.",
            "unit": "recovery events",
            "direction": "higher",
            "aggregation": "scenario count, then seed summary",
            "conditional": "push_disturbance scenario only",
            "censoring": "censored attempts are separate",
            "episode_cap": "only through observed event exposure",
        },
        "recovery_failure_count": {
            "definition": "Number of recovery event_ids closed once by fall, window timeout, or superseding push.",
            "unit": "recovery events",
            "direction": "lower",
            "aggregation": "scenario count, then seed summary",
            "conditional": "push_disturbance scenario only",
            "censoring": "censored attempts are excluded",
            "episode_cap": "only through observed event exposure",
        },
        "recovery_censored_count": {
            "definition": "Number of active recovery event_ids closed at the evaluation horizon without an observed outcome.",
            "unit": "recovery events",
            "direction": "descriptive",
            "aggregation": "scenario count, then seed summary",
            "conditional": "push_disturbance scenario only",
            "censoring": "this is the explicit censoring count",
            "episode_cap": "only through observed event exposure",
        },
        "stance_q_contribution_mean": {
            "definition": "Mean a*q_t after q clipping.",
            "unit": "reward units per policy step",
            "direction": "descriptive",
            "aggregation": "environment-step mean, then seed summary",
            "conditional": "no",
            "censoring": "none",
            "episode_cap": "not directly",
        },
        "swing_q_contribution_mean": {
            "definition": "Mean b*q_t after q clipping.",
            "unit": "reward units per policy step",
            "direction": "descriptive",
            "aggregation": "environment-step mean, then seed summary",
            "conditional": "no",
            "censoring": "none",
            "episode_cap": "not directly",
        },
    }
)


def _as_bool_list(values: Sequence[object], size: int, name: str) -> List[bool]:
    result = [bool(value) for value in values]
    if len(result) != size:
        raise ValueError(f"{name} has length {len(result)}, expected {size}")
    return result


def finite_float(value: object, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def ensure_finite_mapping(values: Mapping[str, object], context: str) -> None:
    for name, value in values.items():
        if value is None or isinstance(value, (str, bool)):
            continue
        finite_float(value, f"{context}.{name}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def atomic_write_json(path: Path, value: object) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def atomic_write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, object]],
    delimiter: str = ",",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


class EpisodeEventTracker:
    """Independent per-environment episode tracker with explicit censoring."""

    FIELDS = (
        "group",
        "training_seed",
        "evaluation_seed",
        "scenario",
        "environment_id",
        "episode_id",
        "start_step",
        "end_step",
        "episode_length_steps",
        "outcome",
        "is_censored",
        "checkpoint_path",
        "checkpoint_sha256",
        "protocol_version",
    )

    def __init__(self, num_envs: int, metadata: Optional[Mapping[str, object]] = None):
        if int(num_envs) <= 0:
            raise ValueError("num_envs must be positive")
        self.num_envs = int(num_envs)
        self.metadata = dict(metadata or {})
        self._initial_accounted = [False] * self.num_envs
        self._episode_lengths = [0] * self.num_envs
        self._episode_start_steps = [1] * self.num_envs
        self._episode_sequence = [0] * self.num_envs
        self.rows: List[Dict[str, object]] = []
        self.initial_reset_suppressed_count = 0
        self.valid_episode_count = 0
        self.fall_event_count = 0
        self.time_limit_event_count = 0
        self.censored_episode_count = 0
        self.first_fall_step: Optional[int] = None
        self._finalized = False

    def suppress_initial_resets(
        self,
        reset_flags: Sequence[object],
        timeout_flags: Optional[Sequence[object]] = None,
    ) -> int:
        resets = _as_bool_list(reset_flags, self.num_envs, "reset_flags")
        if timeout_flags is not None:
            _as_bool_list(timeout_flags, self.num_envs, "timeout_flags")
        added = 0
        for env_id, flag in enumerate(resets):
            if flag and not self._initial_accounted[env_id]:
                self._initial_accounted[env_id] = True
                self.initial_reset_suppressed_count += 1
                added += 1
            elif not self._initial_accounted[env_id]:
                self._initial_accounted[env_id] = True
        return added

    def _append_episode(self, env_id: int, step: int, outcome: str, censored: bool) -> None:
        length = self._episode_lengths[env_id]
        if length <= 0:
            return
        episode_id = self._episode_sequence[env_id]
        row = {
            **self.metadata,
            "environment_id": env_id,
            "episode_id": f"{env_id}:{episode_id}",
            "start_step": self._episode_start_steps[env_id],
            "end_step": step,
            "episode_length_steps": length,
            "outcome": outcome,
            "is_censored": int(censored),
            "protocol_version": PROTOCOL_VERSION,
        }
        self.rows.append(row)
        self._episode_sequence[env_id] += 1

    def record_policy_step(
        self,
        step: int,
        done_flags: Sequence[object],
        timeout_flags: Sequence[object],
    ) -> None:
        if self._finalized:
            raise RuntimeError("episode tracker is already finalized")
        step = int(step)
        if step <= 0:
            raise ValueError("policy step numbers are one-based and must be positive")
        dones = _as_bool_list(done_flags, self.num_envs, "done_flags")
        timeouts = _as_bool_list(timeout_flags, self.num_envs, "timeout_flags")
        for env_id in range(self.num_envs):
            if timeouts[env_id] and not dones[env_id]:
                raise ValueError("a timeout must also be a done event")
            self._episode_lengths[env_id] += 1
            if not dones[env_id]:
                continue
            if timeouts[env_id]:
                outcome = "time_limit"
                self.time_limit_event_count += 1
            else:
                outcome = "fall"
                self.fall_event_count += 1
                if self.first_fall_step is None:
                    self.first_fall_step = step
            self._append_episode(env_id, step, outcome, censored=False)
            self.valid_episode_count += 1
            self._episode_lengths[env_id] = 0
            self._episode_start_steps[env_id] = step + 1

    def finalize(self, horizon_step: int) -> Dict[str, object]:
        if not self._finalized:
            horizon_step = int(horizon_step)
            for env_id, length in enumerate(self._episode_lengths):
                if length <= 0:
                    continue
                self._append_episode(env_id, horizon_step, "right_censored", censored=True)
                self.censored_episode_count += 1
            self._finalized = True
        episode_count = self.valid_episode_count + self.censored_episode_count
        fall_rate = self.fall_event_count / (self.num_envs * max(int(horizon_step), 1))
        falls_per_100 = 100.0 * self.fall_event_count / episode_count if episode_count else 0.0
        survival = (
            (self.time_limit_event_count + self.censored_episode_count) / episode_count
            if episode_count
            else 1.0
        )
        mean_length = (
            statistics.mean(float(row["episode_length_steps"]) for row in self.rows)
            if self.rows
            else 0.0
        )
        return {
            "initial_reset_suppressed_count": self.initial_reset_suppressed_count,
            "valid_episode_count": self.valid_episode_count,
            "episode_count": episode_count,
            "fall_event_count": self.fall_event_count,
            "time_limit_event_count": self.time_limit_event_count,
            "censored_episode_count": self.censored_episode_count,
            "fall_rate_per_env_step": fall_rate,
            "falls_per_100_episodes": falls_per_100,
            "survival_rate_at_1500": survival,
            "first_fall_time_steps": self.first_fall_step or int(horizon_step),
            "first_fall_observed": int(self.first_fall_step is not None),
            "mean_episode_length": mean_length,
        }


class RecoveryEventTracker:
    """Per-environment recovery state machine; every attempt closes once."""

    FIELDS = (
        "group",
        "training_seed",
        "evaluation_seed",
        "scenario",
        "environment_id",
        "event_id",
        "push_step",
        "end_step",
        "outcome",
        "recovery_time_steps",
        "recovery_time_seconds",
        "failure_reason",
        "checkpoint_path",
        "checkpoint_sha256",
        "protocol_version",
    )

    def __init__(
        self,
        num_envs: int,
        policy_dt: float,
        recovery_window_steps: int,
        metadata: Optional[Mapping[str, object]] = None,
    ):
        if int(num_envs) <= 0 or int(recovery_window_steps) <= 0:
            raise ValueError("num_envs and recovery_window_steps must be positive")
        self.num_envs = int(num_envs)
        self.policy_dt = finite_float(policy_dt, "policy_dt")
        self.recovery_window_steps = int(recovery_window_steps)
        self.metadata = dict(metadata or {})
        self._active: List[Optional[Dict[str, object]]] = [None] * self.num_envs
        self._next_event_id = 0
        self.rows: List[Dict[str, object]] = []
        self.recovery_attempt_count = 0
        self.recovery_success_count = 0
        self.recovery_failure_count = 0
        self.recovery_censored_count = 0

    def _close(self, env_id: int, end_step: int, outcome: str, reason: str) -> None:
        event = self._active[env_id]
        if event is None:
            return
        elapsed = max(int(end_step) - int(event["push_step"]) + 1, 0)
        row = {
            **self.metadata,
            "environment_id": env_id,
            "event_id": event["event_id"],
            "push_step": event["push_step"],
            "end_step": int(end_step),
            "outcome": outcome,
            "recovery_time_steps": elapsed,
            "recovery_time_seconds": elapsed * self.policy_dt,
            "failure_reason": reason,
            "protocol_version": PROTOCOL_VERSION,
        }
        self.rows.append(row)
        self._active[env_id] = None
        if outcome == "success":
            self.recovery_success_count += 1
        elif outcome == "failure":
            self.recovery_failure_count += 1
        elif outcome == "censored":
            self.recovery_censored_count += 1
        else:
            raise ValueError(f"unknown recovery outcome {outcome!r}")

    def start_push(self, push_step: int, environment_ids: Optional[Iterable[int]] = None) -> int:
        push_step = int(push_step)
        ids = list(range(self.num_envs)) if environment_ids is None else [int(i) for i in environment_ids]
        for env_id in ids:
            if env_id < 0 or env_id >= self.num_envs:
                raise IndexError(f"environment id {env_id} is out of range")
            if self._active[env_id] is not None:
                self._close(env_id, push_step - 1, "failure", "superseded_by_new_push")
            self._active[env_id] = {
                "event_id": self._next_event_id,
                "push_step": push_step,
            }
            self._next_event_id += 1
            self.recovery_attempt_count += 1
        return len(ids)

    def update(
        self,
        step: int,
        recovered_flags: Sequence[object],
        fall_flags: Sequence[object],
    ) -> None:
        step = int(step)
        recovered = _as_bool_list(recovered_flags, self.num_envs, "recovered_flags")
        falls = _as_bool_list(fall_flags, self.num_envs, "fall_flags")
        for env_id, event in enumerate(self._active):
            if event is None:
                continue
            if falls[env_id]:
                self._close(env_id, step, "failure", "fall")
                continue
            if recovered[env_id]:
                self._close(env_id, step, "success", "")
                continue
            elapsed = step - int(event["push_step"]) + 1
            if elapsed >= self.recovery_window_steps:
                self._close(env_id, step, "failure", "recovery_window_timeout")

    def finalize(self, horizon_step: int) -> Dict[str, object]:
        for env_id, event in enumerate(list(self._active)):
            if event is not None:
                self._close(env_id, int(horizon_step), "censored", "evaluation_horizon")
        resolved = self.recovery_success_count + self.recovery_failure_count
        if self.recovery_attempt_count != resolved + self.recovery_censored_count:
            raise AssertionError("recovery event count identity is violated")
        successful_times = [
            float(row["recovery_time_seconds"])
            for row in self.rows
            if row["outcome"] == "success"
        ]
        return {
            "recovery_attempt_count": self.recovery_attempt_count,
            "recovery_success_count": self.recovery_success_count,
            "recovery_failure_count": self.recovery_failure_count,
            "recovery_censored_count": self.recovery_censored_count,
            "recovery_success_rate": (
                self.recovery_success_count / resolved if resolved else None
            ),
            "recovery_time_success_mean_seconds": (
                statistics.mean(successful_times) if successful_times else None
            ),
            "recovery_time_success_median_seconds": (
                statistics.median(successful_times) if successful_times else None
            ),
        }


Q_METRIC_NAMES = (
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
    "stance_reward",
    "swing_reward",
    "joint_reward",
)


def compute_allocated_q_metrics(
    raw_q_values: Sequence[object],
    clipped_q_values: Sequence[object],
    q_stance_coef: float,
    q_swing_coef: float,
    q_clip: float,
) -> Dict[str, float]:
    raw = [finite_float(value, "raw_q") for value in raw_q_values]
    clipped = [finite_float(value, "clipped_q") for value in clipped_q_values]
    if not raw or len(raw) != len(clipped):
        raise ValueError("raw and clipped q sequences must be non-empty and equal length")
    a = finite_float(q_stance_coef, "q_stance_coef")
    b = finite_float(q_swing_coef, "q_swing_coef")
    clip = finite_float(q_clip, "q_clip")
    stance = [a * value for value in clipped]
    swing = [b * value for value in clipped]
    allocated = [left + right for left, right in zip(stance, swing)]
    result = {
        "raw_q_mean": statistics.mean(raw),
        "raw_q_abs_mean": statistics.mean(abs(value) for value in raw),
        "clipped_q_mean": statistics.mean(clipped),
        "clipped_q_abs_mean": statistics.mean(abs(value) for value in clipped),
        "q_clip_fraction": (
            statistics.mean(abs(value) >= clip - 1e-6 for value in raw)
            if clip > 0.0
            else 0.0
        ),
        "stance_q_contribution_mean": statistics.mean(stance),
        "swing_q_contribution_mean": statistics.mean(swing),
        "allocated_q_sum_mean": statistics.mean(allocated),
        "allocated_q_sum_abs_mean": statistics.mean(abs(value) for value in allocated),
        "allocated_q_l1_mean": statistics.mean(
            abs(left) + abs(right) for left, right in zip(stance, swing)
        ),
    }
    ensure_finite_mapping(result, "allocated_q")
    return result


class MeanMetricAccumulator:
    """Mean of already environment-averaged, finite per-step metrics."""

    def __init__(self, names: Iterable[str]):
        self.names = tuple(names)
        self.sums = {name: 0.0 for name in self.names}
        self.counts = {name: 0 for name in self.names}

    def update(self, values: Mapping[str, object]) -> None:
        for name in self.names:
            value = values.get(name)
            if value is None:
                continue
            number = finite_float(value, name)
            self.sums[name] += number
            self.counts[name] += 1

    def means(self) -> Dict[str, Optional[float]]:
        result: Dict[str, Optional[float]] = {}
        for name in self.names:
            result[name] = (
                self.sums[name] / self.counts[name] if self.counts[name] else None
            )
        ensure_finite_mapping(result, "metric_means")
        return result


def render_metric_definitions_markdown() -> str:
    lines = [
        "# Evaluation-v2 metric definitions",
        "",
        f"Protocol: {PROTOCOL_VERSION}",
        "",
        "All scenario results are first computed within one training-seed checkpoint. Group inference treats the five training seeds as independent samples.",
        "",
        "| metric | definition | unit | preferred direction | aggregation | conditional | censoring | episode-cap sensitivity |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, spec in METRIC_DEFINITIONS.items():
        cells = [
            name,
            spec["definition"],
            spec["unit"],
            spec["direction"],
            spec["aggregation"],
            spec["conditional"],
            spec["censoring"],
            spec["episode_cap"],
        ]
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |")
    lines.extend(
        [
            "",
            "## Episode accounting",
            "",
            "initial_reset_suppressed_count is taken from BaseTask.reset_buf before the explicit evaluation reset. BaseTask initializes reset_buf to one for every environment. The v2 evaluator then calls env.reset(), which invokes reset_idx for every environment and advances one zero-action transition outside the measured horizon. Only subsequent policy actions enter EpisodeEventTracker.",
            "",
            "valid_episode_count counts real fall and time-limit terminations. censored_episode_count counts episodes with at least one measured policy action that remain active at the horizon. episode_count is their sum. No zero-action episode is emitted.",
            "",
            "## Recovery accounting",
            "",
            "Each push/environment pair has a unique event_id and exactly one terminal outcome. The recovery window is the 2-second inter-push interval (100 policy steps). A fall or window timeout is one failure. An active event at the evaluation horizon is one censored event. The identity attempts = success + failure + censored is checked before output.",
            "",
            "Undefined conditional metrics, such as recovery time when no success exists, are written as JSON null and blank CSV cells. NaN and Inf are rejected.",
        ]
    )
    return "\n".join(lines) + "\n"
