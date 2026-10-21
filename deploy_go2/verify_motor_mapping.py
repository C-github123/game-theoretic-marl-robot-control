#!/usr/bin/env python3
"""Passive motor-order verification; this script cannot send motor commands."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR))

from motor_mapping import (  # noqa: E402
    SDK_DOF_ORDER,
    SDK_TO_TRAINING,
    TRAINING_DOF_ORDER,
    TRAINING_TO_SDK,
    sdk_values_to_training,
    training_values_to_sdk,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print mapping or passively observe LowState q changes."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--interface", help="Read-only SDK2 network interface")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=1.0)
    return parser.parse_args()


def print_mapping() -> None:
    print("Training index -> SDK motor index")
    for training_index, sdk_index in enumerate(TRAINING_TO_SDK):
        print(
            f"  {training_index:2d} {TRAINING_DOF_ORDER[training_index]:15s} -> "
            f"{sdk_index:2d} {SDK_DOF_ORDER[sdk_index]}"
        )
    print(f"TRAINING_TO_SDK={TRAINING_TO_SDK.tolist()}")
    print(f"SDK_TO_TRAINING={SDK_TO_TRAINING.tolist()}")


def dry_run() -> None:
    training = np.arange(12, dtype=np.float32)
    sdk = training_values_to_sdk(training, SDK_DOF_ORDER)
    restored = sdk_values_to_training(sdk, SDK_DOF_ORDER)
    print_mapping()
    print(f"training test vector={training.tolist()}")
    print(f"SDK test vector={sdk.tolist()}")
    print(f"round-trip exact={np.array_equal(training, restored)}")
    if not np.array_equal(training, restored):
        raise AssertionError("mapping round trip failed")


def passive_probe(interface: str, samples: int, timeout: float) -> None:
    from transport.sdk2_state import SDK2StateTransport

    print_mapping()
    print("READ-ONLY: manually move one suspended/unpowered joint at a time.")
    print("No command publisher exists; this only reports observed q deltas.")
    transport = SDK2StateTransport(interface)
    first = transport.receive_state(timeout=timeout)
    minimum = first.joint_q.copy()
    maximum = first.joint_q.copy()
    for _ in range(samples - 1):
        state = transport.receive_state(timeout=timeout)
        minimum = np.minimum(minimum, state.joint_q)
        maximum = np.maximum(maximum, state.joint_q)
    transport.close()
    delta = maximum - minimum
    print("Observed SDK-index q range:")
    for index, name in enumerate(SDK_DOF_ORDER):
        print(f"  motor[{index:2d}] {name:15s} delta={delta[index]:.7f} rad")
    print("Use one-joint-at-a-time observations to verify signs and zero offsets.")


def main() -> None:
    args = parse_args()
    if args.dry_run:
        dry_run()
    else:
        if args.samples < 2 or args.timeout <= 0.0:
            raise SystemExit("--samples must be >= 2 and --timeout must be positive")
        passive_probe(args.interface, args.samples, args.timeout)


if __name__ == "__main__":
    main()
