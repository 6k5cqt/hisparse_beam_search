#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
export PIP_DISABLE_PIP_VERSION_CHECK=1
python=.venv-quest/bin/python
run=runs/baseline
"$python" -m pip --timeout 120 --retries 8 --resume-retries 12 install \
    --find-links .cache/wheelhouse --find-links .cache/vllm-wheels \
    'vllm==0.34.0'
"$python" -m pip check
"$python" -m pip freeze >"$run/requirements-vllm.lock"
"$python" -c 'import torch, vllm; print(vllm.__version__, torch.__version__, torch.version.cuda); print(torch.ones(1, device="cuda").item())'
touch "$run/vllm.ok"
