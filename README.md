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

想看某条请求为什么还在等，可以打印每次放行的记录。前两条命令分别演示缓存放不下队首、短请求优先两种情况。各列的含义见[回放示例](docs/walkthrough.md)。

```bash
build-cpu/replay traces/skips.tsv --policy bounded --skip-limit 4 --detail
build-cpu/replay traces/priority.tsv --policy adaptive --slots 1 --detail
build-cpu/replay traces/turn.tsv --policy adaptive-turn --capacity 100 --slots 2 --detail
```

第三行里，第 3 条已经让过一次。第 3 轮空出一个槽，它会先于刚来的第 5 条执行。把策略改成 `adaptive` 再跑一次，就能看到顺序变了。[五条请求的例子](results/turns/README.md)解释了原因。

## GPU 服务

在 Ubuntu 24.04 / WSL2 上测试过，显卡是 RTX 4070 Laptop 8 GB，模型是 Qwen2.5-3B-Instruct Q4_K_M。

模型与程序就绪后，可以在项目根目录运行 `python3 tools/chat.py`。脚本会复用本机 8097 端口上已有的 TokenFlow，否则启动一个临时 FCFS 实例。输入 `/clear` 清空历史，`/exit` 退出。只有脚本自己启动的服务会随之关闭。

### 看一批请求怎么跑

在 WSL 的项目根目录执行 `python3 tools/demo.py`。等终端显示地址，打开 [http://127.0.0.1:18098/monitor](http://127.0.0.1:18098/monitor)，回到终端按回车。每次发 24 条数数题，输入 `q` 关闭临时服务。有[对话数据](results/dialogue/README.md)时，加上 `--oasst` 就能换成真实中英文问题。用 `--policy sjf` 可以切换到最短任务优先。

想看队列积压时会发生什么，可以改成每秒发 6 条，连续发 72 条。下面这组把排队上限设为 2 秒。监控页底部会显示有多少请求因队满、预测超时或实际超时被拒绝。去掉 `--oasst` 可以直接用数数题。

```bash
python3 tools/demo.py --oasst --rate 6 --max-queue-ms 2000 --admission predict
```

如果已经用 `bash tools/serve.sh 8097 adaptive` 启动了服务，直接打开 [8097 的监控页](http://127.0.0.1:8097/monitor)。演示脚本会额外加载一份模型，建议一次只启动一个服务。

<details>
<summary>查看监控页和计时口径</summary>

![24 条并发请求运行中的监控页](docs/live-monitor.png)

页面每秒读一次 `/metrics`，曲线保留最近一分钟。等待数包含网络层已接收、推理线程还未取走的请求。输出速度取相邻两次采样间的可见 token 增量除以时间。页面只读统计，不显示问题和答案。

KV 条形图里，深色是当前执行的序列已经送进模型的逻辑位置，浅色是预留但还没用的位置。两者合起来才是准入时扣除的预算。不能从这里读出整卡显存占用。

延迟按最近 128 条完成请求计算 P95。首 token 从服务接收请求计到模型采样出第一个非结束 token，未输出文本 token 的请求不参与这一项。每 token 时间只统计至少输出两个 token 的请求。压测报告里的首字从客户端发送计到收到非空文本，另含网络和编码时间。

</details>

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

服务使用贪心解码。`messages` 按 user、assistant 交替排列，以 user 开始和结束，最多 63 条、正文合计 12000 字节。每次请求都按聊天模板重新编码全部上下文，服务端不保存会话。终端客户端在上下文超限时先移除最早的完整对话轮次。输入长度加上 `max_tokens` 不能超过 4096。

带 `finish_reason` 的事件保留 `tokenflow` 字段，其中 `tokens` 不计结束标记。传入 `"stream_options":{"include_usage":true}` 后，在 `[DONE]` 之前还会返回一条 `choices` 为空的用量事件，`usage.completion_tokens` 包含采样到的结束标记。

单独检查 GPU 加载和并发输出可以运行 `bash tools/probe.sh`，见[测试记录](results/README.md)。

</details>

`bash tools/serve.sh 8097 fcfs` 在 8097 端口启动服务，按到达顺序调度。把 `fcfs` 换成 `sjf`、`hrrn`、`fit`、`bounded`、`fixed`、`guarded`、`cooldown`、`adaptive-cap` 或 `adaptive` 可以切换策略。

另有两种实验策略。`adaptive-one` 最多允许被超过一次。`adaptive-turn` 允许继续超过，但要给已经让过、现在又放得下的请求留出执行机会。可以在监控页观察小预算下的排队情况。

```bash
python3 tools/demo.py --oasst --policy adaptive-turn --budget 640 --rate 6 --max-queue-ms 2000 --admission shadow
```

最多同时跑 4 条请求，共用 8192 个 KV 缓存位置。排队和运行中的请求合计达到 32 条后，新请求返回 HTTP 429。

第三个参数可以收紧调度器的预算。例如 `bash tools/serve.sh 8097 bounded 320` 限制所有运行中请求合计预留 320 个位置。引擎仍分配 8192 个位置。单条请求的输入长度加输出上限超过预算或 4096 时返回 HTTP 413。当前预算和已预留量见 `/metrics` 的 `kv_budget` 和 `reserved`。

### 限制排队时间

`bash tools/serve.sh 8097 adaptive 8192 2000 expire` 将排队时间限制为 2000 毫秒。第四个参数默认为 0，关闭限时。设置正数时，最后一个参数可选以下模式，省略时使用 `predict`。

|模式|何时返回 HTTP 429|
|---|---|
|`expire`|调度前发现请求等满了指定时间|
|`predict`|[试排](src/admission.cpp)预计会等到上限时提前拒绝，已排队的请求仍检查到期时间|
|`shadow`|记录试排预测，实际行为同 `expire`，用于检查误判|
|`risk-shadow`|用不同的回答长度多试排 32 次，只记结果，到期才拒绝|
|`consensus`|原预测和至少 24 次试排都超时才提前拒绝，保留到期检查|

最后两种仅支持 `adaptive`。可以运行 `python3 tools/demo.py --oasst --rate 6 --max-queue-ms 2000 --admission consensus`。采样时，`expired_draws` 记录试排中有几次超时，`scenario_us` 是额外计算用时。原预测未超时时，`consensus` 会跳过采样。

32 条在途请求的限制始终有效。开启限时后，服务等到请求获准执行才发送 SSE 响应头，排队阶段可以直接返回 JSON 错误。`reason` 区分 `queue_full`、`queue_expired` 和 `queue_predicted`。预测值见 `predicted_wait_ms`，单位为毫秒。

排队限时只管还没开始执行的请求。adaptive 自带的两秒等待保护只禁止后续请求越过它，两项设置相互独立。

在 `shadow` 下，排到时限一半还没获准执行的请求会再估一次。`review_at_ms` 是复估时已经等了多久，`reviewed_wait_ms` 是复估的排队总时长。两次估计都不会触发提前拒绝。

## 测试记录

- [第 49 条为什么没跑上](results/dispatch/README.md)原本预计等 249 毫秒，结果等到两秒超时。打开[逐条回放](results/dispatch/index.html)，可以看到后来三条都超过了它，只有一条拿走了它能用的空位。

- [保护已经让过一次的请求](results/turns/README.md)后，用[四批新问题](results/replications/README.md)复测。640 个 KV 位置、每秒 6 条，两秒内收到首字且完成的请求从 179/288 增至 190/288。完成请求的平均总耗时从 1.78 秒升到 1.83 秒。两边都有[68 条输出上限为 256 的请求排队超时](results/blocking/README.md)。

- [多试排 32 次有用吗](results/scenarios/README.md)在 72 个新问题上比较了两种预测。新规则在观测组少误判了 11 次，也漏掉了另外 12 次实际超时。打开[图表](results/scenarios/index.html)可以逐条看它改变了哪些判断。

- [排队超过两秒怎么办](results/admission/README.md)比较了不限时、到期拒绝和预测准入。每秒 6 条时，不限时和预测准入分别有 43 和 85 条在两秒内收到首字并最终完成。把[图表](results/admission/index.html)里的首字目标拖到八秒，结果变成了 102 和 87 条。

- [持续发送请求](results/arrival/README.md)时，每秒 2.75 条仍然全部成功，但首字 P95 已经超过 1 秒。把速率提高到每秒 6 条，[队列](results/arrival/queue.svg)很快就满了。

- [短请求先跑，长请求要多等多久](results/mixed/README.md)用 120 条新问题对比 5 种策略。和 FCFS 相比，`adaptive` 平均完成时间缩短了 7.7%，完成 P95 却增加了 9.0%。在[离线图表](results/mixed/index.html)里选第 1 轮第 2 批，能看到第 33 条在 SJF 下被超过 13 次。

- [固定服务时间的回放](results/controlled/README.md)用同一批实测记录比较 45 组配置。只改插队上限、等待保护阈值和估时方法，能单独看排队顺序的影响。

- [与 llama-server 的对照](results/serving/README.md)使用相同的模型、聊天模板实现、4 个执行槽和 8192 个 KV 位置，用同一个客户端交替压测两个服务。下载[离线图表](results/serving/index.html)可按批次比较同一条请求的首字和完成时间。

- [限制插队次数的对照实验](results/budget/README.md)里，第 54 个问题被后面的请求超过了 16 次。用 [交互图](results/budget/budget.html) 切换 `fit` 和 `bounded`，可以看到给插队次数设上限后，哪些人提前拿到首字，哪些人要多等一会儿。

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
