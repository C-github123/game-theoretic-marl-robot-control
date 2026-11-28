#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--queue" ]]; then
  shift
  exec "${UNIFIED_PYTHON:-/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python}" -B "$SCRIPT_DIR/unified_queue.py" launch "$@"
fi
exec "${UNIFIED_PYTHON:-/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python}" -B "$SCRIPT_DIR/unified_jobs.py" train "$@"
