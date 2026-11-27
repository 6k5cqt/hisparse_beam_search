#!/usr/bin/env bash
set -euo pipefail
source configs/env.sh
.venv/bin/python -m pip --version >/dev/null
until [[ -f runs/setup/venv.ok && -f runs/setup/assets.ok ]]; do sleep 10; done
.venv/bin/python -m pip install 'accelerate==1.12.0'
.venv/bin/python -m pip freeze > runs/setup/requirements.lock
nvidia-smi >runs/setup/nvidia-smi.txt
nvcc --version >runs/setup/nvcc.txt
if [[ ! -f runs/setup/model.ok ]]; then
    .venv/bin/python -u src/pilot.py --smoke --output runs/smoke
    touch runs/setup/model.ok
fi
until [[ -f runs/setup/quest-build.checked || ( -f runs/setup/quest-estimate-native.ok && -f runs/setup/quest-topk-native.ok ) ]]; do sleep 10; done
.venv/bin/python -u src/pilot.py --output runs/pilot
touch runs/pilot/trace.ok
.venv/bin/python -u src/analyze.py runs/pilot
touch runs/pilot/analysis.ok
pair_count=$(.venv/bin/python -c 'import json; print(json.load(open("runs/pilot/summary.json"))["primary"]["matched_prompt_count"])')
if (( pair_count < 12 )); then
    .venv/bin/python -u src/pilot.py --matched --output runs/matched
    .venv/bin/python -u src/analyze.py runs/matched
    touch runs/matched/analysis.ok
fi
touch runs/pilot/complete.ok
