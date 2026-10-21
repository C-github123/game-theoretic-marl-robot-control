"""Explicit training DOF order and guarded robot-SDK order conversion."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


TRAINING_DOF_ORDER: Tuple[str, ...] = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)

# Confirmed by the installed official Unitree SDK2 Python Go2 constants:
# example/go2/low_level/unitree_legged_const.py, lines 1-13, commit
# 18b9ef8e57e69b73c5e9b301b8481fce16a44b9b.
SDK_DOF_ORDER: Tuple[str, ...] = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)

SDK_MOTOR_ORDER_STATUS = "CONFIRMED"
SDK_MOTOR_ORDER_EVIDENCE = (
    "unitree_sdk2_python/example/go2/low_level/unitree_legged_const.py:1-13 "
    "@ 18b9ef8e57e69b73c5e9b301b8481fce16a44b9b"
)

# Backward-compatible name retained for callers created during phase 1.
COMMON_GO2_SDK_CANDIDATE_ORDER_UNVERIFIED = SDK_DOF_ORDER

TRAINING_TO_SDK = np.asarray([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.int64)
SDK_TO_TRAINING = np.asarray([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.int64)


def mapping_for_verified_sdk_order(sdk_order: Sequence[str]) -> Dict[str, np.ndarray]:
    order = tuple(sdk_order)
    if len(order) != 12 or len(set(order)) != 12:
        raise ValueError("verified SDK order must contain 12 unique joint names")
    if set(order) != set(TRAINING_DOF_ORDER):
        raise ValueError("verified SDK order does not match the twelve training joints")
    training_to_sdk = np.asarray(
        [order.index(name) for name in TRAINING_DOF_ORDER], dtype=np.int64
    )
    sdk_to_training = np.asarray(
        [TRAINING_DOF_ORDER.index(name) for name in order], dtype=np.int64
    )
    return {
        "training_to_sdk": training_to_sdk,
        "sdk_to_training": sdk_to_training,
    }


def training_values_to_sdk(values: np.ndarray, verified_sdk_order: Sequence[str]) -> np.ndarray:
    source = np.asarray(values)
    if source.shape[-1] != 12:
        raise ValueError("training values must have final dimension 12")
    mapping = mapping_for_verified_sdk_order(verified_sdk_order)["training_to_sdk"]
    output = np.empty_like(source)
    output[..., mapping] = source
    return output


def sdk_values_to_training(values: np.ndarray, verified_sdk_order: Sequence[str]) -> np.ndarray:
    source = np.asarray(values)
    if source.shape[-1] != 12:
        raise ValueError("SDK values must have final dimension 12")
    mapping = mapping_for_verified_sdk_order(verified_sdk_order)["sdk_to_training"]
    return source[..., mapping]
