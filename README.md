# TokenFlow

用 C++20 写的单卡大模型推理服务。模型加载和计算交给 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13689)，请求排队、组批、KV 预算和 SSE 输出在这里实现。

[自动构建测试](https://github.com/ptlks/TokenFlow/actions/workflows/cpu.yml)会检查 CPU 模块、HTTP 服务和已归档实验的离线复算。GPU 实测条件另见各实验记录。

## 正在生成的回答，碰上长输入会停多久？

让 Qwen 持续生成两条回答，每隔 1.5 秒再同时发来两条长输入。整段处理时，正在读回答的人最长要等 245 毫秒才能看到下一个 token。把输入分块后，最长停顿降到了 36 毫秒，新来的问题要多等一会儿才出字。

|预填充方式|背景流最长停顿|新输入首字 P95|
|---|---:|---:|
|一次读完整段|245.4 ms|254.7 ms|
|每条每轮最多 64 个 token|35.9 ms|412.5 ms|
|全批每轮共享 64 个 token，先给解码留位置|28.7 ms|487.6 ms|

![长输入到达时，两条背景流的输出间隔](results/prefill/waveform.png)

表格汇总 18 次回放，图里是第一次。RTX 4070 Laptop 8 GB，Qwen2.5-3B-Instruct Q4_K_M，4 个执行槽，合成输入各 784 个 token。[完整实验](results/prefill/README.md)里有生成数据和画图的命令。

两条回答各占一个位置，剩下 62 个，正好给两条新输入各 31 个。那直接把每条上限改成 31 呢？两条等长输入的 12 次对照里，分配过程完全相同。换成一长一短，差别就出来了。[逐轮看这 64 个位置怎么分](results/allocation/README.md)

## 重发同一条问题，回答怎么变了？

我试着在空闲槽里留下上一轮的输入 KV。重试时只重算最后一个 token，首字很快，但 24 次里有 7 次生成的文本变了。把复用长度退到上一个完整分块，同一批重试的输出都和关闭缓存时一致，首字中位数从 171.7 ms 降到 17.4 ms。[这次用的是单请求回放](results/alignment/README.md)，每条最多生成 24 个 token。

并发时，第一轮留下的 KV 还在吗？同样最多执行 4 条请求，只留 4 个序列编号，48 次追问命中 12 次。开放 8 个编号，命中 45 次。两组用的是同一份每秒 6 条的到达计划，空闲前缀都最多占 4096 个位置。[看排队和首字时间](results/history/README.md)

## 加执行槽，能让更多请求达标吗？

在[首段文本计时](results/timing/README.md)里，目标每秒 6 条、开启缓存时，首字最慢的 5 条平均在调度队列等了 1263 ms。把执行槽从 4 个加到 6 个会怎样？

[另做两轮对照](results/width/README.md)，固定 8 个序列编号和 8192 个 KV 位置。6 槽的首字 P95 从 1585 ms 降到 1125 ms，但后续出字变慢了。首字要求 500 ms 以内，每个请求的平均输出间隔要求 25 ms 以内，4 槽有 45/96 条达标，6 槽有 36/96 条。把间隔放宽到 30 ms，6 槽就有 57 条达标。[下载仓库后可自行调节目标](results/width/index.html)。

8 槽时，有些追问开始得太早，上一条请求还没完成，前缀也就无从复用。让客户端等同一会话的上条回答收完再发，[前两轮对照](results/followup/README.md)中 48 次追问命中从 19 次升至 47 次。算上发送前的等待，31 条更早看到首字，17 条更晚。随后换两份到达计划复测，第 4 轮虽然追问全部命中，首字 P95 却从 650.0 ms 升到 765.8 ms。

在服务端加入有界同会话前缀等待（`TOKENFLOW_PREFIX_DEFER_MS=300` + `TOKENFLOW_PREFIX_DEFER_V2=1`）后，同一 4 轮到达计划下无需客户端等待，追问首字 P95 为 805.1 ms（`open` 1308.5 ms，`serial` 860.3 ms），第 4 轮从 806.9 ms 降至 577.0 ms。27 次主动等待中有 26 次等到前序完成并全部命中，1 次修正释放；全体达标数仍是 114/192，低于 `serial` 的 121/192，第 3 轮 index=20 也慢于 `open` 124.3 ms、慢于 `serial` 600.4 ms。[逐条对照](results/defer/README.md)。

## 把上一轮回答也留在 KV 里，会更快还是更挤？

在真实多轮对话中，默认缓存只保留输入前缀。开启 `TOKENFLOW_PREFIX_GENERATED=1` 后，只保留**确实送回过模型**的回答 token（排除未进入 KV 的最终采样 token / EOS）。6 会话 × 3 轮回放（`prefix_tokens=4096`）中，36/36 条与无缓存基线贪心输出 SHA256 100% 一致，第 2–3 轮追问平均首字从 `133.4 ms`（无缓存）与 `61.2 ms`（仅输入前缀）进一步降至 `32.4 ms`；但在紧预算压力反例（`prefix_tokens=1024`，4 会话轮询）下，更长的回答 KV 触发提前淘汰，总复用反而从 `576` 跌至 `0`、首字变慢 `13.0 ms`。[多轮回答 KV 对照](results/prefix-generated/report.md)。

把 V2 有界等待与单轮共享预算 `TOKENFLOW_STEP_TOKENS=64` 联动后，3 轮均衡 2×2 双因素实验显示：`B3 (+V2 + Step 64)` 同时拿到最低背景流间隔 P95（`22.13 ms`）、最低追问首字 P95（`135.43 ms`，较 `B0` 降 60.1%）和最高 TPOT 达标吞吐（`156.59 tok/s`，+9.4%）；同时诚实保留了背景 P99 略升 `2.35 ms` 及无共享前缀短提示反例下共享预算吞吐下降 5–7% 的代价。[2×2 双因素实验](results/step-defer/report.md)。

针对多会话紧预算淘汰，比较了确定性 `lru` / `freq` / `density` 及带跨退役周期活跃分层的 `decay`（`TOKENFLOW_PREFIX_EVICT`）。`budget=1024` 下 `freq/density` 在抗一次性长回答污染场景提高复用 40.0%（`3840 → 5376`），但在热点骤变场景因冷启动自淘汰锁死跌至 `2304`；`decay` 将热点骤变拉回 `6656` 并取得三类负载最高总复用与最少淘汰，但因热点骤变仍低于 `lru` 13.3% 未通过严格的 10% 单场景退化守门，因此默认策略保持 `lru`。[四策略淘汰对照](results/prefix-evict/report.md)。

在紧预算（`prefix_tokens=2048`）多轮+长回答干扰+背景流+重叠追问的复合场景下，单独开启回答 KV 配合 LRU（`A_only`）总复用反而下降 30.4%，而全栈组合 `A + B + E3 (decay)` 将复用翻倍至 `18,560`（+110.1%）、追问 P95 从 `291.7 ms` 降至 `134.4 ms`、TPOT 达标吞吐升至 `113.3 tok/s`，312/312 请求输出 SHA256 与基线 100% 一致（背景 P99 略升至 `36.3 ms`）。[全栈综合对照](results/ab-combined/report.md)。

![A+B+E3 全栈综合对照](results/ab-combined/ab_combined.png)

## 不用显卡也能跑

在 Linux 或 WSL 里准备 CMake 3.22+、Ninja 和 C++20 编译器。从仓库根目录执行。

```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j3
ctest --test-dir build-cpu --output-on-failure
build-cpu/replay traces/turn.tsv --capacity 100 --slots 2 --policy adaptive-turn --detail
```

看输出的 `id` 和 `start` 两列。第 3 轮空出一个槽，3 号已经让过一次，这次轮到它。把最后一行的策略换成 `adaptive` 再跑，刚来的 5 号会先执行。[这五条请求怎么排](results/turns/README.md) · [更多回放例子](docs/walkthrough.md)

## GPU 服务

按[运行说明](docs/usage.md)下载模型、编译并启动服务。如果用原来的 4 槽配置，运行 `bash tools/serve.sh 8097 fcfs`，再打开[本机监控](http://127.0.0.1:8097/monitor)。另开一个终端，用 `python3 tools/chat.py` 对话。默认按每条输入分块 64 个 token。

## 从哪里看代码

- [推理循环](src/server.cpp)每轮移除已完成或断开的请求，补入队列中的请求，再把预填充和解码放进同一批。[单步预算](src/token_plan.hpp)控制这批能放多少个 token。
- [调度器](src/scheduler.cpp)决定谁先跑，[准入检查](src/admission.cpp)在队列副本上估计需要等多久。[KV 峰值](src/kv_peak.hpp)按请求最迟结束的轮次检查占用。
- [HTTP 服务](src/http.cpp)通过 Boost.Asio 发送流式响应，给每个客户端限制未写完的帧数和字节数。
- [空闲前缀](src/prefix_pool.hpp)按同一批请求能复用的输入总量分配序列。默认关闭，[开启方法](docs/usage.md)。

## 其他实验

[并发从 8 增到 24，为什么吞吐没怎么涨](results/profile/README.md) · [第 49 条为什么没排上](results/dispatch/README.md) · [KV 预算大了，谁先受益](results/sweep/README.md) · [与 llama-server 对照](results/serving/README.md) · [全部记录](docs/experiments.md)
