# Reproducibility

## Offline tables and figures (portable; validated)

Extract the full Release ZIP, install numpy / pandas / matplotlib, and run `python analyze_results.py` from the extracted directory. This checks all raw step/episode/result hashes and reconstructs the main table and the 7-configuration sensitivity tables and figures. `VALIDATION.json` records the completed validation counts. `sha256sum -c SHA256SUMS` verifies every bundled file before regeneration (regeneration can change plot metadata/hashes).

## Simulation replay

Requires a compatible NVIDIA GPU, the separately installed Isaac Gym Python package, and the original training environment dependencies (recorded in `sensitivity/configs/ours_legacy_s1.json` and the historical environment audit). Isaac Gym binaries are not bundled. Source snapshots and Go2 assets are included.

`run_evaluations.py` is the exact local execution driver and records original-machine interpreter/cache/data locations. For another machine, use `replay_eval.py`, an additional adapter that resolves frozen metric modules and command sequences inside the archive and writes to `sensitivity/replay_eval/`. It does not overwrite the reported evaluations. Example after installing the compatible environment:

```bash
cd /path/to/extracted/go2_20260915
export KL_ROOT="$PWD/sensitivity"
export KL_METHOD=ours KL_MODE=analytic_kl_v1 KL_SEED=1
export SENS_GROUP=QS_LOW
export SENS_RUN="$KL_ROOT/checkpoints/qscale_0p00075_s1_3000"
export PYTHONPATH="$KL_ROOT/scripts:$KL_ROOT/source_snapshot/ours:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR=/tmp/go2_replay_extensions
python "$KL_ROOT/scripts/replay_eval.py" --root "$KL_ROOT" --training-seed 1 --scenario nominal
```

Use each run's `controlled_resolved_config.json` to identify its three hyperparameters. Valid scenarios are nominal, low_friction, push_disturbance, command_change. `audit/*_verification.json` binds each selected checkpoint to a SHA-256. The relocation-only replay adapter is provided for convenience; the reported new evaluations use `sensitivity_eval.py`. Cross-machine bitwise physics reproducibility is not claimed.

## Provenance

The main comparison was completed on September 7, 2026. Sensitivity model training was completed on September 9, including infrastructure recovery of q_clip=0.015 seed 1. This package adds the missing 72 evaluations on September 15 using the frozen v2/v3 sampling/event logic. The center is reused from the original comparison. Checkpoint selection is always the final iteration 3000.

The historic `comparison/paper_finalization/scripts/paper_finalize.py` refers to the original full four-group controller experiment, including legacy data. Use the top-level `analyze_results.py` for this selected analytic-KL package. Legacy report fragments are included as historical context; they are not new hyperparameter sensitivity results.

The full archive contains 24 final checkpoints (6 main comparison and 18 new sensitivity). It omits intermediate checkpoints, TensorBoard binaries, and per-minibatch scheduler logs; original source locations and final checkpoint hashes are preserved. Scalar histories and training diagnostics are included. Private conversation/request files, authentication files, and simulator runtime caches are excluded.

## q_clip 结果边界

三个 q_clip 设置在同一种子下的最终 checkpoint 完全相同，已导出的 clipping 指标均为零。必须连同 `QCLIP_INTERPRETATION.md` 和 `sensitivity/audit/qclip_identity_audit.json` 一起解释，不能据此声称裁剪机制有效。
