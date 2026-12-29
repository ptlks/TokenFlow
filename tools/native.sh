#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
backend="$PWD/.local/llama-b13689"
runtime="$PWD/.local/cudart-llama-b13689-bin-ubuntu-cuda-12.8-x64"
export LD_LIBRARY_PATH="$backend:$runtime:${LD_LIBRARY_PATH:-/usr/lib/wsl/lib}"
# Use the same built-in chat template implementation as llama_chat_apply_template.
exec "$backend/llama-server" -m "$PWD/.local/qwen.gguf" --offline \
    --host 127.0.0.1 --port "${1:-18099}" --no-webui --no-jinja \
    -ngl 99 --fit off -c 8192 -np 4 --kv-unified -b 256 -ub 256 \
    --cont-batching --no-cache-prompt --cache-ram 0 --temp 0 --no-warmup --log-verbosity 2
