#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
run=runs/baseline
nvidia-smi -q >"$run/gpu.txt"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=/usr/local/cuda
export PYTHONPATH="$AISYS_ROOT/src"
headers="$XDG_CACHE_HOME/python-dev/usr/include"
if [[ -f "$headers/python3.12/Python.h" ]]; then
    export CPATH="$headers/python3.12:$headers:${CPATH:-}"
fi

case "$*" in
    capture)
        [[ -f "$run/model.ok" ]]
        .venv/bin/python -u src/capture_qwen_quest.py >"$run/qwen-capture.log" 2>&1
        ;;
    hisparse)
        [[ -f "$run/vllm.ok" ]]
        .venv-quest/bin/python -u src/check_hisparse_pages.py >"$run/hisparse-pages.log" 2>&1
        if [[ -f "$run/qwen-first-layer-kv.pt" && -f "$run/qwen-page-union.json" ]]; then
            .venv-quest/bin/python -u src/check_hisparse_pages.py --real >"$run/hisparse-qwen-pages.log" 2>&1
        fi
        ;;
    beam)
        [[ -f "$run/model.ok" && -f "$run/vllm.ok" ]]
        .venv-quest/bin/python -u src/check_vllm_beam.py >"$run/vllm-beam.log" 2>&1
        ;;
    integrated)
        [[ -f "$run/model.ok" && -f "$run/vllm.ok" ]]
        .venv-quest/bin/python -u src/check_vllm_quest.py >"$run/vllm-quest-integration.log" 2>&1
        ;;
    ""|all)
        bash "$0" capture
        bash "$0" hisparse
        bash "$0" beam
        bash "$0" integrated
        ;;
    *)
        echo "Usage: bash $0 [capture|hisparse|beam|integrated|all]" >&2
        exit 2
        ;;
esac
