# Release verification — 2026-10-21

Environment: Python 3.8, existing unitree_rl Conda environment. CPU checks only.

- Standalone offline deployment: **83/83 PASS**; two-actor inference p95 0.228 ms on this host.
- Motor index mapping: exact round-trip **PASS**.
- Joint target limiter: **192/192 PASS**, including NumPy/PyTorch parity.
- B750 local mock exit gate: **170/170 PASS**; hardware tests 0; control messages 0.
- Copied source/model SHA256 manifest: **PASS**.

Historical reports and their original JSON summaries are preserved unchanged. The current limiter test includes an additional 0.08-rad margin and backend parity checks; older reports describe 144 cases. The test regenerates its JSON summary when run.

No live robot, network state subscriber, actuator control or MuJoCo test was run for this release. These results do not qualify the default policy for hardware use.
