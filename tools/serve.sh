#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
backend="$PWD/.local/llama-b13689"
runtime="$PWD/.local/cudart-llama-b13689-bin-ubuntu-cuda-12.8-x64"
export LD_LIBRARY_PATH="$backend:$runtime:${LD_LIBRARY_PATH:-/usr/lib/wsl/lib}"
exec build/tokenflow "$PWD/.local/qwen.gguf" "$backend" "${1:-8097}" "${2:-guarded}" "${3:-8192}" "${4:-0}" "${5:-}"
