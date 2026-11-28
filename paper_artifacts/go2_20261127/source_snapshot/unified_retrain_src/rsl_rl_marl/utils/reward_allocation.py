"""Pure reward-allocation helpers shared by training, evaluation, and tests."""

from __future__ import annotations

import math
from typing import NamedTuple, Optional, Tuple


DEFAULT_Q_STANCE_COEF = 1.0
DEFAULT_Q_SWING_COEF = -1.0


class RewardAllocationResult(NamedTuple):
    stance_reward: object
    swing_reward: object
    stance_q_contribution: object
    swing_q_contribution: object
    allocated_q_sum: object


def _finite_coefficient(name: str, value: float) -> float:
    coefficient = float(value)
    if not math.isfinite(coefficient):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return coefficient


def apply_reward_allocation(
    base_stance_reward,
    base_swing_reward,
    q_t,
    q_stance_coef: float,
    q_swing_coef: float,
) -> RewardAllocationResult:
    """Allocate an already-computed ``q_t`` without changing its construction."""

    a = _finite_coefficient("q_stance_coef", q_stance_coef)
    b = _finite_coefficient("q_swing_coef", q_swing_coef)
    stance_q_contribution = a * q_t
    swing_q_contribution = b * q_t
    return RewardAllocationResult(
        stance_reward=base_stance_reward + stance_q_contribution,
        swing_reward=base_swing_reward + swing_q_contribution,
        stance_q_contribution=stance_q_contribution,
        swing_q_contribution=swing_q_contribution,
        allocated_q_sum=stance_q_contribution + swing_q_contribution,
    )


def allocation_constants(q_stance_coef: float, q_swing_coef: float) -> dict:
    a = _finite_coefficient("q_stance_coef", q_stance_coef)
    b = _finite_coefficient("q_swing_coef", q_swing_coef)
    return {
        "q_stance_coef": a,
        "q_swing_coef": b,
        "allocation_sum": a + b,
        "allocation_gap": a - b,
        "abs_allocation_strength": abs(a) + abs(b),
    }


def resolve_reward_allocation_coefficients(
    q_stance_coef: Optional[float],
    q_swing_coef: Optional[float],
    *,
    disable_zero_sum_reward: bool = False,
    one_sided_zero_sum: bool = False,
    disable_q_reward: bool = False,
) -> Tuple[float, float]:
    """Resolve explicit coefficients while preserving legacy flag semantics.

    Explicit coefficients must be supplied as a pair. Legacy flags retain their
    historical effects when no explicit pair is supplied. If both interfaces are
    used, only a semantically identical pair is accepted.
    """

    explicit_stance = q_stance_coef is not None
    explicit_swing = q_swing_coef is not None
    if explicit_stance != explicit_swing:
        raise ValueError(
            "--q-stance-coef and --q-swing-coef must be supplied together"
        )

    if explicit_stance:
        requested = (
            _finite_coefficient("--q-stance-coef", q_stance_coef),
            _finite_coefficient("--q-swing-coef", q_swing_coef),
        )
        expected = None
        active_flags = []
        if disable_q_reward:
            expected = (0.0, 0.0)
            active_flags.append("--disable-q-reward")
        if disable_zero_sum_reward:
            expected = (0.0, 0.0)
            active_flags.append("--disable-zero-sum-reward")
        if one_sided_zero_sum:
            active_flags.append("--one-sided-zero-sum")
            if expected is None:
                expected = (1.0, 0.0)

        if expected is not None and not all(
            math.isclose(actual, legacy, rel_tol=0.0, abs_tol=1e-12)
            for actual, legacy in zip(requested, expected)
        ):
            flags = ", ".join(active_flags)
            raise ValueError(
                "explicit reward-allocation coefficients "
                f"{requested} conflict with {flags}, whose effective q allocation is "
                f"{expected}"
            )
        return requested

    if one_sided_zero_sum:
        return 1.0, 0.0
    return DEFAULT_Q_STANCE_COEF, DEFAULT_Q_SWING_COEF

