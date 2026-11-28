#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${UNIFIED_PYTHON:-/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python}" -B "$SCRIPT_DIR/unified_jobs.py" eval "$@"
