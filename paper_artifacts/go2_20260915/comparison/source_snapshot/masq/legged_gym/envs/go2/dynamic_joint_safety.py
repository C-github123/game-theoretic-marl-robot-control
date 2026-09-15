"""Dynamic joint-limit risk metric shared by robust-training experiments.

This is an engineering metric, not a control-invariant-set proof.  It assumes
constant braking acceleration after a fixed reaction delay and deliberately
keeps lower/upper boundary calculations separate.
"""

from __future__ import annotations

from typing import Dict

import torch


def compute_dynamic_joint_safety(
    q: torch.Tensor,
    dq: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    reaction_time_s: float,
    braking_accel_rad_s2: float,
) -> Dict[str, torch.Tensor]:
    """Compute directional distances, stopping distances, and safety margin.

    ``d_stop = v_toward * reaction_time + v_toward**2 / (2*a_brake)``.
    A negative directional margin means that this model estimates insufficient
    room to stop before the corresponding physical joint limit.
    """
    if q.shape != dq.shape:
        raise ValueError(f"q/dq shapes differ: {tuple(q.shape)} vs {tuple(dq.shape)}")
    if reaction_time_s < 0.0:
        raise ValueError("reaction_time_s must be non-negative")
    if braking_accel_rad_s2 <= 0.0:
        raise ValueError("braking_accel_rad_s2 must be positive")
    lower_t = torch.as_tensor(lower, dtype=q.dtype, device=q.device)
    upper_t = torch.as_tensor(upper, dtype=q.dtype, device=q.device)
    distance_to_lower = q - lower_t
    distance_to_upper = upper_t - q
    velocity_toward_lower = torch.relu(-dq)
    velocity_toward_upper = torch.relu(dq)
    denom = 2.0 * float(braking_accel_rad_s2)
    braking_distance_lower = (
        float(reaction_time_s) * velocity_toward_lower
        + torch.square(velocity_toward_lower) / denom
    )
    braking_distance_upper = (
        float(reaction_time_s) * velocity_toward_upper
        + torch.square(velocity_toward_upper) / denom
    )
    margin_lower = distance_to_lower - braking_distance_lower
    margin_upper = distance_to_upper - braking_distance_upper
    return {
        "distance_to_lower": distance_to_lower,
        "distance_to_upper": distance_to_upper,
        "velocity_toward_lower": velocity_toward_lower,
        "velocity_toward_upper": velocity_toward_upper,
        "estimated_braking_distance_lower": braking_distance_lower,
        "estimated_braking_distance_upper": braking_distance_upper,
        "dynamic_safety_margin_lower": margin_lower,
        "dynamic_safety_margin_upper": margin_upper,
        "dynamic_safety_margin": torch.minimum(margin_lower, margin_upper),
    }


def compute_directional_dynamic_penalty(
    metric: Dict[str, torch.Tensor], *, proximity_band_rad: float
) -> Dict[str, torch.Tensor]:
    """Gate unsafe flags and penalties by direction and boundary proximity."""
    if proximity_band_rad <= 0.0:
        raise ValueError("proximity_band_rad must be positive")
    band = float(proximity_band_rad)
    toward_lower = metric["velocity_toward_lower"] > 0.0
    toward_upper = metric["velocity_toward_upper"] > 0.0
    unsafe_lower = toward_lower & (metric["dynamic_safety_margin_lower"] < 0.0)
    unsafe_upper = toward_upper & (metric["dynamic_safety_margin_upper"] < 0.0)
    active_lower = toward_lower & (metric["distance_to_lower"] < band)
    active_upper = toward_upper & (metric["distance_to_upper"] < band)
    lower_penalty = (
        torch.relu(-metric["dynamic_safety_margin_lower"])
        / band
        * active_lower.float()
    )
    upper_penalty = (
        torch.relu(-metric["dynamic_safety_margin_upper"])
        / band
        * active_upper.float()
    )
    return {
        "dynamic_unsafe_joint": unsafe_lower | unsafe_upper,
        "dynamic_penalty_active": active_lower | active_upper,
        "dynamic_penalty_by_joint": torch.maximum(
            lower_penalty, upper_penalty
        ).clamp(max=1.0),
    }
