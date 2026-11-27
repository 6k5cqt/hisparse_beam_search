#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=/usr/local/cuda PYTHONPATH="$AISYS_ROOT/src"
headers="$XDG_CACHE_HOME/python-dev/usr/include"
if [[ -f "$headers/python3.12/Python.h" ]]; then
    export CPATH="$headers/python3.12:$headers:${CPATH:-}"
fi
exec .venv-quest/bin/python -u src/background_benchmarks.py "$@"
