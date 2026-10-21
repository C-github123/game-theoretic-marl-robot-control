"""Shared training/deployment q-target safety layer.

The public :func:`apply_joint_target_limiter` dispatches to NumPy or PyTorch
without changing the limiter equation.  Isaac Gym fine-tuning therefore uses
the exact target transform used by the deployment controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


LIMITER_MODES = ("hard_limit", "smooth_limit")
EXPERIMENT_MARGINS_RAD = (0.0, 0.02, 0.05, 0.08)
SIM2REAL_FINETUNE_MARGINS_RAD = (0.02, 0.05, 0.08)
SMOOTH_WIDTH_RAD = 0.2


@dataclass(frozen=True)
class LimitedJointTargets:
    raw_q_target: Any
    safe_q_target: Any
    delta_q: Any
    correction_abs: Any
    active: Any


def _validate_common(mode: str, margin_rad: float, smooth_width_rad: float) -> tuple:
    if mode not in LIMITER_MODES:
        raise ValueError(f"unknown joint target limiter: {mode!r}")
    margin = float(margin_rad)
    width = float(smooth_width_rad)
    if margin not in EXPERIMENT_MARGINS_RAD:
        raise ValueError(
            f"margin_rad must be one of {EXPERIMENT_MARGINS_RAD}, got {margin}"
        )
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("smooth_width_rad must be finite and positive")
    return margin, width


def _apply_torch_joint_target_limiter(
    raw_q_target,
    joint_lower,
    joint_upper,
    *,
    mode: str,
    margin_rad: float,
    smooth_width_rad: float,
) -> LimitedJointTargets:
    # Import lazily: Isaac Gym requires its modules to be imported before torch.
    import torch

    margin, width = _validate_common(mode, margin_rad, smooth_width_rad)
    raw = raw_q_target
    if not torch.is_tensor(raw):
        raise TypeError("raw_q_target must be a torch.Tensor")
    lower = torch.as_tensor(joint_lower, dtype=raw.dtype, device=raw.device)
    upper = torch.as_tensor(joint_upper, dtype=raw.dtype, device=raw.device)
    if lower.shape != upper.shape or tuple(raw.shape[-lower.ndim :]) != tuple(lower.shape):
        raise ValueError(
            f"raw/lower/upper shapes differ: {tuple(raw.shape)}, "
            f"{tuple(lower.shape)}, {tuple(upper.shape)}"
        )
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("raw q target must be finite")
    if not bool(torch.isfinite(lower).all()) or not bool(torch.isfinite(upper).all()):
        raise ValueError("joint limits must be finite")

    safe_lower = lower + margin
    safe_upper = upper - margin
    if bool(torch.any(safe_lower >= safe_upper)):
        raise ValueError("joint-limit margin collapses a safe interval")
    if mode == "smooth_limit" and bool(torch.any(2.0 * width >= safe_upper - safe_lower)):
        raise ValueError("smooth shoulders overlap for at least one joint")

    if mode == "hard_limit":
        safe = torch.clamp(raw, min=safe_lower, max=safe_upper)
    else:
        lower_join = safe_lower + width
        upper_join = safe_upper - width
        # Clamp exponent arguments at zero. torch.where evaluates both branches;
        # this avoids overflow in an unused exponential for extreme actor output.
        lower_exp = torch.minimum((raw - lower_join) / width, torch.zeros_like(raw))
        upper_exp = torch.minimum(-(raw - upper_join) / width, torch.zeros_like(raw))
        lower_shoulder = safe_lower + width * torch.exp(lower_exp)
        upper_shoulder = safe_upper - width * torch.exp(upper_exp)
        safe = torch.where(raw < lower_join, lower_shoulder, raw)
        safe = torch.where(raw > upper_join, upper_shoulder, safe)
        # A final physical clamp is a numerical guard; the analytic shoulders
        # already remain strictly inside these bounds.
        safe = torch.clamp(safe, min=safe_lower, max=safe_upper)

    delta = safe - raw
    correction = torch.abs(delta)
    return LimitedJointTargets(
        raw_q_target=raw,
        safe_q_target=safe,
        delta_q=delta,
        correction_abs=correction,
        active=correction > 1.0e-9,
    )


def apply_joint_target_limiter(
    raw_q_target: Sequence[float],
    joint_lower: Sequence[float],
    joint_upper: Sequence[float],
    *,
    mode: str,
    margin_rad: float,
    smooth_width_rad: float = SMOOTH_WIDTH_RAD,
) -> LimitedJointTargets:
    """Map raw q targets to the shared training/deployment safe target.

    ``hard_limit`` clips to ``[lower + margin, upper - margin]``.

    ``smooth_limit`` is identity in the interior. Within ``smooth_width_rad``
    of either safe boundary it uses a C1 exponential shoulder whose derivative
    is one at the identity join and which approaches the safe boundary
    asymptotically. It is continuous, monotonic, and never crosses the bound.
    """
    module = type(raw_q_target).__module__
    if module == "torch" or module.startswith("torch."):
        return _apply_torch_joint_target_limiter(
            raw_q_target,
            joint_lower,
            joint_upper,
            mode=mode,
            margin_rad=margin_rad,
            smooth_width_rad=smooth_width_rad,
        )

    margin, width = _validate_common(mode, margin_rad, smooth_width_rad)

    # Isaac Gym actors and the deployment TorchScript policies both emit
    # float32. Keep the NumPy deployment branch in the same dtype so the
    # correction and active mask have exactly the training-side semantics.
    raw = np.asarray(raw_q_target, dtype=np.float32)
    lower = np.asarray(joint_lower, dtype=np.float32)
    upper = np.asarray(joint_upper, dtype=np.float32)
    if lower.shape != upper.shape or raw.shape[-len(lower.shape):] != lower.shape:
        raise ValueError(
            f"raw/lower/upper shapes differ: {raw.shape}, {lower.shape}, {upper.shape}"
        )
    if not np.isfinite(raw).all() or not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("raw q target and joint limits must be finite")
    safe_lower_1d = lower + margin
    safe_upper_1d = upper - margin
    safe_lower = np.broadcast_to(safe_lower_1d, raw.shape)
    safe_upper = np.broadcast_to(safe_upper_1d, raw.shape)
    if np.any(safe_lower >= safe_upper):
        raise ValueError("joint-limit margin collapses a safe interval")
    if mode == "smooth_limit" and np.any(2.0 * width >= safe_upper - safe_lower):
        raise ValueError("smooth shoulders overlap for at least one joint")

    if mode == "hard_limit":
        safe = np.clip(raw, safe_lower, safe_upper)
    else:
        safe = raw.copy()
        lower_join = safe_lower + width
        upper_join = safe_upper - width
        lower_mask = raw < lower_join
        upper_mask = raw > upper_join
        safe[lower_mask] = safe_lower[lower_mask] + width * np.exp(
            (raw[lower_mask] - lower_join[lower_mask]) / width
        )
        safe[upper_mask] = safe_upper[upper_mask] - width * np.exp(
            -(raw[upper_mask] - upper_join[upper_mask]) / width
        )

    delta = safe - raw
    correction = np.abs(delta)
    active = correction > 1.0e-9
    return LimitedJointTargets(
        raw_q_target=raw.astype(np.float32),
        safe_q_target=safe.astype(np.float32),
        delta_q=delta.astype(np.float32),
        correction_abs=correction.astype(np.float32),
        active=active,
    )
