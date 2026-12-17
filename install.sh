#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3.12 -m venv .venv_m3fd
source .venv_m3fd/bin/activate
python -m pip install -U pip
# 默认使用本机已验证的官方 cu128 组合：torch 2.11.0 + torchvision 0.26.0。可用 TORCH_INDEX 覆盖。
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url "$TORCH_INDEX"
python src/check_cuda.py
python -m pip install -U -r requirements.txt
python -m pip check
python src/check_cuda.py
mkdir -p outputs/logs
python -m pip freeze > outputs/logs/requirements.lock
python -m unittest discover -s tests -v
