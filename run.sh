#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv_m3fd/bin/activate
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg YOLO_AUTOINSTALL=false
exec python -u src/main.py "$@"
