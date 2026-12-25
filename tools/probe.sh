#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
backend="$PWD/.local/llama-b13689"
runtime="$PWD/.local/cudart-llama-b13689-bin-ubuntu-cuda-12.8-x64"
export LD_LIBRARY_PATH="$backend:$runtime:${LD_LIBRARY_PATH:-/usr/lib/wsl/lib}"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTOKENFLOW_GPU=ON
cmake --build build
ctest --test-dir build --output-on-failure
build/probe "$PWD/.local/qwen.gguf" "$backend" 2>build/engine.log | tee build/probe.log

