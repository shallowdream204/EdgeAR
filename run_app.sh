#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export GRADIO_SERVER_NAME="${GRADIO_SERVER_NAME:-0.0.0.0}"
export GRADIO_SERVER_PORT="${GRADIO_SERVER_PORT:-7860}"
export GRADIO_ANALYTICS_ENABLED=False
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
# Set PYTHON to reuse an existing environment, or create .venv in this folder.
exec "${PYTHON:-.venv/bin/python}" -u app.py
