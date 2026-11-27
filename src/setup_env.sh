#!/usr/bin/env bash
set -euxo pipefail
source configs/env.sh
python3 -m venv .venv
python="$AISYS_ROOT/.venv/bin/python"
"$python" -m pip --timeout 120 --retries 8 install pip==25.3
"$python" -u src/download_torch_wheels.py
"$python" -m pip install --no-index --no-deps .cache/wheelhouse/*.whl
"$python" -m pip --timeout 120 --retries 8 install \
    filelock typing-extensions setuptools sympy networkx jinja2 fsspec cuda-pathfinder \
    "transformers==4.57.3" "huggingface_hub==0.36.0" "accelerate==1.12.0" \
    "sentencepiece==0.2.1" "protobuf==5.29.5" "pyarrow==22.0.0" "numpy==2.2.6" "matplotlib==3.10.7" "cmake==3.31.10" "ninja==1.13.0" wheel
"$python" -m pip check
"$python" -m pip freeze >runs/setup/requirements.lock
touch runs/setup/venv.ok
