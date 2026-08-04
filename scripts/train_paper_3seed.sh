#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

EXP_NAME="${EXP_NAME:-paper_go2_mappo_3seed}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/experiments/paper_main3seed}"
COMPARE_DIR="${OUT_DIR}/zero_sum_compare"
mkdir -p "${OUT_DIR}/train_logs" "${COMPARE_DIR}" "${OUT_DIR}/tmp"
export TMPDIR="${OUT_DIR}/tmp"
export TEMP="${OUT_DIR}/tmp"
export TMP="${OUT_DIR}/tmp"

for seed in 1 2 3; do
  echo "Training Cooperative MAPPO, seed ${seed}"
  "${PYTHON_BIN}" legged_gym/scripts/train_mappo.py \
    --task=go2_mappo \
    --headless \
    --max_iterations=3000 \
    --experiment_name="${EXP_NAME}" \
    --run_name="baseline_s${seed}_3000" \
    --seed="${seed}" \
    --role-reward-scale=1.0 \
    --adv-q-scale=0.0 \
    --disable-zero-sum-reward \
    --zero-sum-compare-dir="${COMPARE_DIR}" \
    2>&1 | tee "${OUT_DIR}/train_logs/baseline_s${seed}.log"

  echo "Training game-theoretic MAPPO, seed ${seed}"
  "${PYTHON_BIN}" legged_gym/scripts/train_mappo.py \
    --task=go2_mappo \
    --headless \
    --max_iterations=3000 \
    --experiment_name="${EXP_NAME}" \
    --run_name="zero_sum_q0015_s${seed}_3000" \
    --seed="${seed}" \
    --role-reward-scale=1.0 \
    --adv-q-scale=0.0015 \
    --q-kappa=0.20 \
    --q-clip=0.03 \
    --zero-sum-warmup-iter=80 \
    --zero-sum-ramp-end-iter=140 \
    --zero-sum-compare-dir="${COMPARE_DIR}" \
    2>&1 | tee "${OUT_DIR}/train_logs/zero_sum_q0015_s${seed}.log"
done

