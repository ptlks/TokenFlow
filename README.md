# TokenFlow

用 C++20 和 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13689) 写的单卡推理服务，用来比较几种请求调度策略。

调度代码在 [src/scheduler.cpp](src/scheduler.cpp)。[推理服务](src/server.cpp)和[回放程序](src/replay.cpp)共用这份代码，调试时不用加载模型。

## 编译和回放

需要 CMake 3.22+、Ninja 和支持 C++20 的编译器。

```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu
ctest --test-dir build-cpu --output-on-failure
build-cpu/replay traces/pressure.tsv
```

[pressure.tsv](traces/pressure.tsv) 里有 8 条请求，分两批到达。最后一列是模拟耗时，回放程序用它决定何时释放资源。调度器只能看到前面几列的估计值。

## GPU 服务

在 Ubuntu 24.04 / WSL2 上测试过，显卡是 RTX 4070 Laptop 8 GB，模型是 Qwen2.5-3B-Instruct Q4_K_M。

<details>
<summary>下载模型、编译并启动服务</summary>

另外需要 NVIDIA 驱动、Python 3.12、curl 和 Boost 1.83 开发头文件。模型和推理库放在 `.local/`。

```bash
python3 tools/bootstrap.py
curl -fL -C - -o .local/qwen.gguf.part https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
echo "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d  .local/qwen.gguf.part" | sha256sum -c - && mv -n .local/qwen.gguf.part .local/qwen.gguf
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTOKENFLOW_GPU=ON -DTOKENFLOW_SERVER=ON
cmake --build build -j 3
ctest --test-dir build --output-on-failure
bash tools/serve.sh 8097 guarded
```

服务只监听本机。另开一个终端测试 SSE 接口。

```bash
curl -N http://127.0.0.1:8097/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"用两句话解释 KV Cache。"}],"max_tokens":96,"stream":true}'
curl http://127.0.0.1:8097/metrics
```

只支持单轮对话和贪心解码。输入长度加上 `max_tokens` 不能超过 4096。排队时间和生成时间在最后一个带 `finish_reason` 的 SSE 事件的 `tokenflow` 字段里。

单独检查 GPU 加载和并发输出可以运行 `bash tools/probe.sh`，见[测试记录](results/README.md)。

</details>

`bash tools/serve.sh 8097 fcfs` 在 8097 端口启动服务，按到达顺序调度。把 `fcfs` 换成 `sjf`、`hrrn`、`fit`、`fixed`、`guarded` 或 `cooldown` 可以切换策略。

最多同时跑 4 条请求，共用 8192 个 KV 缓存位置。排队和运行中的请求合计达到 32 条后，新请求返回 HTTP 429。

## 测试记录

- [OpenAssistant 对话压测](results/dialogue/README.md)选了 120 条中英文首问。最长的输入只有 138 个 token，4 个并发槽都占满了，KV 缓存还有空余。这组数据主要看并发数对首字延迟的影响。[交互图表](results/dialogue/index.html)下载后可直接用浏览器打开。
- [长输入测试](results/warm/summary.md)专门测回填。队首请求暂时放不下时，调度器可以让后面占用更小的请求先跑。压力测试里，`cooldown` 比 `guarded` 少回填了两次。队首平均少等了 549 ms，后面那条请求平均晚了 688 ms 才收到第一个字。

<details>
<summary>复现回填对照实验</summary>

编译好服务后执行以下命令。脚本会在本机 18098 端口启动临时实例，结果写入 `build/`。

```bash
python3 tools/warm.py --profile base --policies guarded fixed fcfs
python3 tools/warm.py --profile tight --policies fixed guarded fcfs
python3 tools/warm.py --profile tight --policies cooldown
python3 tools/warm.py --profile base --policies cooldown
python3 tools/report.py build
```

也可以直接用仓库里的数据复算表格： `python3 tools/report.py results/warm`。

</details>
