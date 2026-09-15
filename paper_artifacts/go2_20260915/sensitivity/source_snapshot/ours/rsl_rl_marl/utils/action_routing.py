import torch


def route_actions_by_leg(
    swing_actions: torch.Tensor,
    stance_actions: torch.Tensor,
    stance_weight_by_leg: torch.Tensor,
    dof_leg_ids: torch.Tensor,
) -> torch.Tensor:
    """Blend two 12-dof policies into the actually applied action tensor.

    ``stance_weight_by_leg`` is shaped ``(num_envs, num_legs)`` in canonical
    leg order.  Values may be binary for hard routing or continuous in [0, 1]
    for phase-transition smoothing.
    """
    if swing_actions.shape != stance_actions.shape:
        raise ValueError(
            "swing_actions and stance_actions must have the same shape, got "
            f"{tuple(swing_actions.shape)} and {tuple(stance_actions.shape)}"
        )
    if swing_actions.dim() != 2:
        raise ValueError(f"actions must be 2-D, got shape {tuple(swing_actions.shape)}")

    dof_leg_ids = dof_leg_ids.to(device=stance_weight_by_leg.device, dtype=torch.long)
    if dof_leg_ids.numel() != swing_actions.shape[1]:
        raise ValueError(
            f"dof_leg_ids has {dof_leg_ids.numel()} entries for "
            f"{swing_actions.shape[1]} action dimensions"
        )

    stance_weight_by_dof = stance_weight_by_leg[:, dof_leg_ids].to(swing_actions.device)
    return stance_weight_by_dof * stance_actions + (1.0 - stance_weight_by_dof) * swing_actions

