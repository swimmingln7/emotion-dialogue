#!/usr/bin/env bash
# Source this file after activating conda_env in each new shell.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
set -o pipefail
export PYTHONHASHSEED=0
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1
export HF_HOME="$PROJECT_ROOT/work_cloud/cache/huggingface"
export PIP_CACHE_DIR="$PROJECT_ROOT/work_cloud/cache/pip"
mkdir -p work_cloud/cache artifacts/environment artifacts/logs
