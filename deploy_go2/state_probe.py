#!/usr/bin/env python3
"""Print read-only Unitree SDK2 LowState packets. No command symbols are used."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR))

from motor_mapping import SDK_DOF_ORDER  # noqa: E402
from transport.sdk2_state import SDK2StateTransport  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read rt/lowstate and print IMU/joint data; never publish LowCmd."
    )
    parser.add_argument("--interface", required=True, help="Network interface, e.g. eth0")
    parser.add_argument("--topic", default="rt/lowstate")
    parser.add_argument("--timeout", type=float, default=1.0)
    parser.add_argument(
        "--samples", type=int, default=0, help="Stop after N packets; 0 means Ctrl+C"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.timeout <= 0.0 or args.samples < 0:
        raise SystemExit("--timeout must be positive and --samples non-negative")

    print("READ-ONLY MODE: subscriber only; LowCmd publishing is not implemented")
    print(f"topic={args.topic} interface={args.interface}")
    print("SDK motor indices:")
    for index, name in enumerate(SDK_DOF_ORDER):
        print(f"  {index:2d}: {name}")

    transport = SDK2StateTransport(args.interface, topic=args.topic)
    count = 0
    first_time = None
    last_tick = None
    try:
        while args.samples == 0 or count < args.samples:
            try:
                state = transport.receive_state(timeout=args.timeout)
            except TimeoutError as exc:
                print(f"TIMEOUT: {exc}", flush=True)
                continue
            now = time.monotonic()
            first_time = now if first_time is None else first_time
            count += 1
            elapsed = max(now - first_time, 1.0e-12)
            frequency = 0.0 if count == 1 else (count - 1) / elapsed
            tick_fresh = last_tick is None or state.source_tick != last_tick
            last_tick = state.source_tick
            arrays = (
                state.imu_quaternion,
                state.imu_gyro,
                state.imu_accelerometer,
                state.joint_q,
                state.joint_dq,
            )
            finite = all(np.isfinite(value).all() for value in arrays)
            print(
                f"sample={count} tick={state.source_tick} fresh_tick={tick_fresh} "
                f"age_ms={state.age_seconds * 1000.0:.3f} rate_hz={frequency:.2f} "
                f"finite={finite}"
            )
            print(f"  imu.quaternion[wxyz]={state.imu_quaternion.tolist()}")
            print(f"  imu.gyroscope={state.imu_gyro.tolist()}")
            print(f"  imu.accelerometer={state.imu_accelerometer.tolist()}")
            for index, name in enumerate(SDK_DOF_ORDER):
                print(
                    f"  motor[{index:2d}] {name:15s} "
                    f"q={state.joint_q[index]: .7f} dq={state.joint_dq[index]: .7f}"
                )
    except KeyboardInterrupt:
        print("Stopped by Ctrl+C")
    finally:
        transport.close()


if __name__ == "__main__":
    main()
