from typing import Dict, Sequence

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


def compose_leg_actions(
    actions_by_leg: Dict[str, torch.Tensor],
    leg_names: Sequence[str],
    dof_leg_ids: torch.Tensor,
    named_joint_indices=None,
) -> torch.Tensor:
    """Place one 3-DoF leg action into each matching robot joint slot."""
    if tuple(actions_by_leg.keys()) != tuple(leg_names):
        raise ValueError(
            "leg action keys must be in canonical order "
            f"{tuple(leg_names)}, got {tuple(actions_by_leg.keys())}"
        )

    reference = actions_by_leg[leg_names[0]]
    if reference.dim() != 2:
        raise ValueError(
            f"leg actions must be 2-D, got shape {tuple(reference.shape)}"
        )

    dof_leg_ids = dof_leg_ids.to(device=reference.device, dtype=torch.long)
    joint_action = reference.new_zeros(reference.shape[0], dof_leg_ids.numel())
    for leg_id, leg_name in enumerate(leg_names):
        leg_action = actions_by_leg[leg_name]
        joint_indices = (torch.tensor(named_joint_indices[leg_name], device=reference.device)
                         if named_joint_indices is not None else
                         torch.nonzero(dof_leg_ids == leg_id, as_tuple=False).flatten())
        if joint_indices.numel() != leg_action.shape[1]:
            raise ValueError(
                f"{leg_name} supplies {leg_action.shape[1]} actions for "
                f"{joint_indices.numel()} mapped joints"
            )
        if leg_action.shape[0] != reference.shape[0]:
            raise ValueError(
                f"{leg_name} batch size {leg_action.shape[0]} does not match "
                f"{reference.shape[0]}"
            )
        joint_action[:, joint_indices] = leg_action.to(reference.device)
    return joint_action
