#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
SIM_DEVICE="${SIM_DEVICE:-cuda:0}"
RL_DEVICE="${RL_DEVICE:-cuda:0}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/paper_results/reproduced}"
OUT_CSV="${OUT_CSV:-${OUT_DIR}/robustness_eval.csv}"
LOG_DIR="${OUT_DIR}/eval_logs"
mkdir -p "${LOG_DIR}"

if [[ -e "${OUT_CSV}" ]]; then
  echo "Refusing to append to existing result file: ${OUT_CSV}" >&2
  echo "Move it away or set OUT_CSV to a new path." >&2
  exit 2
fi

declare -A EXPERIMENTS=(
  [baseline_s1]="rough_go2_mappo_main3seed"
  [zero_sum_q0015_s1]="rough_go2_mappo_main3seed"
  [baseline_s2]="rough_go2_mappo_main3seed_fixed"
  [zero_sum_q0015_s2]="rough_go2_mappo_main3seed_fixed"
  [baseline_s3]="rough_go2_mappo_main3seed_fixed"
  [zero_sum_q0015_s3]="rough_go2_mappo_main3seed_fixed"
)

declare -A RUN_DIRS=(
  [baseline_s1]="May22_14-24-57_baseline_s1_3000"
  [zero_sum_q0015_s1]="May22_16-04-19_zero_sum_q0015_s1_3000"
  [baseline_s2]="May23_18-28-50_baseline_s2_3000"
  [zero_sum_q0015_s2]="May23_19-52-14_zero_sum_q0015_s2_3000"
  [baseline_s3]="May23_21-04-32_baseline_s3_3000"
  [zero_sum_q0015_s3]="May23_22-05-04_zero_sum_q0015_s3_3000"
)

labels=(baseline_s1 zero_sum_q0015_s1 baseline_s2 zero_sum_q0015_s2 baseline_s3 zero_sum_q0015_s3)
scenarios=(low_friction push command_change)

for label in "${labels[@]}"; do
  if [[ "${label}" == baseline_* ]]; then
    reward_args=(
      --adv-q-scale=0.0
      --disable-zero-sum-reward
    )
  else
    reward_args=(
      --adv-q-scale=0.0015
      --q-kappa=0.20
      --q-clip=0.03
      --zero-sum-warmup-iter=80
      --zero-sum-ramp-end-iter=140
    )
  fi

  for scenario in "${scenarios[@]}"; do
    echo "Evaluating ${label} / ${scenario}"
    "${PYTHON_BIN}" legged_gym/scripts/eval_mappo_robustness.py \
      --task=go2_mappo \
      --headless \
      --seed=1 \
      --experiment_name="${EXPERIMENTS[$label]}" \
      --load_run="${RUN_DIRS[$label]}" \
      --checkpoint=3000 \
      --sim_device="${SIM_DEVICE}" \
      --rl_device="${RL_DEVICE}" \
      --eval-scenario="${scenario}" \
      --eval-num-envs=512 \
      --eval-steps=1500 \
      --eval-out="${OUT_CSV}" \
      --eval-run-label="${label}" \
      "${reward_args[@]}" \
      2>&1 | tee "${LOG_DIR}/${label}_${scenario}.log"
  done
done

echo "Results written to ${OUT_CSV}"
