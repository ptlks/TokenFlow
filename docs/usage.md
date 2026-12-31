# 运行 TokenFlow

以下命令均从仓库根目录执行。没有模型时可以先跑[调度回放](../README.md)。第一次开 GPU 服务，先按下方“下载模型、编译并启动服务”准备依赖。


在 Ubuntu 24.04 / WSL2 上测试过，显卡是 RTX 4070 Laptop 8 GB，模型是 Qwen2.5-3B-Instruct Q4_K_M。

模型与程序就绪后，可以在项目根目录运行 `python3 tools/chat.py`。脚本会复用本机 8097 端口上已有的 TokenFlow，否则启动一个临时 FCFS 实例。输入 `/clear` 清空历史，`/exit` 退出。只有脚本自己启动的服务会随之关闭。

### 看一批请求怎么跑

在 WSL 的项目根目录执行 `python3 tools/demo.py`。等终端显示地址，打开 [http://127.0.0.1:18098/monitor](http://127.0.0.1:18098/monitor)，回到终端按回车。每次发 24 条数数题，输入 `q` 关闭临时服务。有[对话数据](../results/dialogue/README.md)时，加上 `--oasst` 就能换成真实中英文问题。用 `--policy sjf` 可以切换到最短任务优先。

想看队列积压时会发生什么，可以改成每秒发 6 条，连续发 72 条。下面这组把排队上限设为 2 秒。监控页底部会显示有多少请求因队满、预测超时或实际超时被拒绝。去掉 `--oasst` 可以直接用数数题。

```bash
python3 tools/demo.py --oasst --rate 6 --max-queue-ms 2000 --admission predict
```

如果已经用 `bash tools/serve.sh 8097 adaptive` 启动了服务，直接打开 [8097 的监控页](http://127.0.0.1:8097/monitor)。演示脚本会额外加载一份模型，建议一次只启动一个服务。

<details>
<summary>查看监控页和计时口径</summary>

![24 条并发请求运行中的监控页](live-monitor.png)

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

单独检查 GPU 加载和并发输出可以运行 `bash tools/probe.sh`，见[测试记录](../results/README.md)。

</details>

`bash tools/serve.sh 8097 fcfs` 在 8097 端口启动服务，按到达顺序调度。把 `fcfs` 换成 `sjf`、`hrrn`、`fit`、`bounded`、`fixed`、`guarded`、`cooldown`、`adaptive-cap` 或 `adaptive` 可以切换策略。

还有三个实验选项。`adaptive-peak` 用[同时占用峰值](../results/peak/README.md)预留 KV，最多 4 槽。`adaptive-one` 最多允许被超过一次。`adaptive-turn` 允许继续超过，但要给已经让过、现在又放得下的请求留出执行机会。可以在监控页观察小预算下的排队情况。

```bash
python3 tools/demo.py --oasst --policy adaptive-turn --budget 640 --rate 6 --max-queue-ms 2000 --admission shadow
```

默认同时跑 4 条请求，共用 8192 个 KV 缓存位置。排队和运行中的请求合计达到 32 条后，新请求返回 HTTP 429。

第三个参数可以收紧调度器的预算。例如 `bash tools/serve.sh 8097 bounded 320` 限制所有运行中请求合计预留 320 个位置。引擎仍分配 8192 个位置。单条请求的输入长度加输出上限超过预算或 4096 时返回 HTTP 413。当前预算和已预留量见 `/metrics` 的 `kv_budget` 和 `reserved`。

### 首段文本计时

用 `TOKENFLOW_TIMING=1 bash tools/serve.sh 8097 fcfs` 启动。默认关闭，状态见 `/metrics` 的 `request_timing`。开启后，正常完成的 SSE 结束帧在 `tokenflow.timing_v1` 中增加以下字段，单位为毫秒。

|字段|计时区间|
|---|---|
|`inbox_ms`|HTTP 请求通过校验到推理线程开始处理这条输入，包括等待前一批结束或同组前面请求的处理时间。|
|`tokenize_ms`|套用聊天模板并分词。|
|`queue_ms`|分词完成到选中该请求的调度轮开始，包括估时和等待执行槽。前三项相加等于 `tokenflow.wait_ms`。|
|`first_text_service_ms`|从该轮决策时刻到首段非空 UTF-8 文本就绪，截止于 SSE 编码前。|
|`first_text_server_ms`|以上四项之和。客户端首字还包括请求发送、解析和接收 SSE 等开销。|
|`model_batch_ms`、`first_text_model_batch_ms`|该请求参与的整批模型调用从开始到同步结束的累计墙钟时间，分别统计到请求完成和首段文本就绪。|

`prefill_tokens`、`decode_tokens` 记录实际送入模型的 token 数，`prefill_rounds`、`decode_rounds` 记录参与的批次数。`first_text_rounds` 截止首段文本就绪。未产生非空文本时省略所有 `first_text_*` 字段。首个 token 可能只有部分 UTF-8 字节，此时首段文本会晚于监控页的首 token。

同一次模型调用会计入多个参与者，不能把各请求的模型批耗时相加当作 GPU 成本。要看最慢请求，先按完整请求选样，再拆分阶段。详见[计时实验](../results/timing/README.md)和[执行槽对照](../results/width/README.md)。

### 限制排队时间

`bash tools/serve.sh 8097 adaptive 8192 2000 expire` 将排队时间限制为 2000 毫秒。第四个参数默认为 0，关闭限时。设置正数时，最后一个参数可选以下模式，省略时使用 `predict`。

|模式|何时返回 HTTP 429|
|---|---|
|`expire`|调度前发现请求等满了指定时间|
|`predict`|[试排](../src/admission.cpp)预计会等到上限时提前拒绝，已排队的请求仍检查到期时间|
|`shadow`|记录试排预测，实际行为同 `expire`，用于检查误判|
|`risk-shadow`|用不同的回答长度多试排 32 次，只记结果，到期才拒绝|
|`consensus`|原预测和至少 24 次试排都超时才提前拒绝，保留到期检查|

最后两种仅支持 `adaptive`。可以运行 `python3 tools/demo.py --oasst --rate 6 --max-queue-ms 2000 --admission consensus`。采样时，`expired_draws` 记录试排中有几次超时，`scenario_us` 是额外计算用时。原预测未超时时，`consensus` 会跳过采样。

32 条在途请求的限制始终有效。开启限时后，服务等到请求获准执行才发送 SSE 响应头，排队阶段可以直接返回 JSON 错误。`reason` 区分 `queue_full`、`queue_expired` 和 `queue_predicted`。预测值见 `predicted_wait_ms`，单位为毫秒。

排队限时只管还没开始执行的请求。adaptive 自带的两秒等待保护只禁止后续请求越过它，两项设置相互独立。

在 `shadow` 下，排到时限一半还没获准执行的请求会再估一次。`review_at_ms` 是复估时已经等了多久，`reviewed_wait_ms` 是复估的排队总时长。两次估计都不会触发提前拒绝。


## 并发和单步输入量

以下示例每次单独启动一个服务。未配置时，调度器使用 4 个执行槽，每条活跃输入每轮最多预填充 64 个 token。设 `TOKENFLOW_SLOTS` 可选择 1 到 8 个槽。若要对比槽数，可以用 `TOKENFLOW_ENGINE_SLOTS` 固定后端容量，它不能小于调度槽数。

~~~bash
TOKENFLOW_SLOTS=8 bash tools/serve.sh 8097 fcfs
TOKENFLOW_STEP_TOKENS=64 bash tools/serve.sh 8097 fcfs
TOKENFLOW_CHUNK_TOKENS=31 bash tools/serve.sh 8097 fcfs
~~~

第二行使用[单轮共享预算](../results/prefill/README.md)。每条正在解码的请求占一个位置，剩余位置分给新输入。正数预算不能低于槽数或高于引擎批上限。0 表示沿用固定分块。这个开关控制一轮送给模型的 token 数。启动脚本的第三个参数控制所有在运行请求可以占用的 KV 位置总数。两者单位相似，作用时间不同。

第三行将固定分块改为每条每轮最多 31 个。可选 1 到 64，非默认值与共享预算、adaptive-peak、逐轮调度回放不能同时用。用[逐步回放](../results/allocation/index.html)看每条固定上限和全批共享上限的区别。

`/metrics` 返回 `slots`、`engine_slots`、`max_batch_tokens`、`chunk_tokens`、`step_token_budget` 和 `peak_step_tokens`。累计的 `prefill_tokens`、`decode_tokens` 统计实际送入模型的输入量，和响应中实际输出的 `tokens` 不同。

## 多轮对话复用前缀

默认不保留 KV。在第一个终端启动服务，在第二个终端运行 `python3 tools/chat.py`。先发一段超过 64 个 token 的材料，再接着问。命中时终端会显示复用了多少个输入 token。打开[监控页](http://127.0.0.1:8097/monitor)可以看到空闲缓存和累计命中数。

~~~bash
TOKENFLOW_PREFIX_TOKENS=2048 bash tools/serve.sh 8097 fcfs
~~~

聊天脚本为每次会话生成一个随机键。`/clear` 清除客户端历史并换键，旧缓存会在被覆盖、回收或服务退出时释放。自行发请求时，在 JSON 顶层加 `"prompt_cache_key":"demo-1"`。键可用 1 至 96 个英文字母、数字、下划线、点和短横线。必须同时匹配会话键和从头连续相等的输入 token。不同会话不要共用键。键由客户端自行指定，不提供身份认证，服务绑定在本机回环地址。

|设置|含义|
|---|---|
|`TOKENFLOW_PREFIX_TOKENS`|所有空闲序列合计最多保留的位置数，0 关闭。开启时不能超过 KV 总预算，且不能低于当前对齐下的有效最小可命中长度 `ceil(32 / prefix_alignment) * prefix_alignment`（默认按 64 对齐时至少为 64；关闭对齐时至少为 32）。|
|`TOKENFLOW_PREFIX_EVICT`|可选 `lru`（默认）、`freq`、`density` 或 `decay`。非默认策略要求 `TOKENFLOW_PREFIX_TOKENS` 大于 0。`/metrics` 的 `prefix_evict` 显示当前策略。|
|`TOKENFLOW_PREFIX_GENERATED`|Defaults to `0` (prompt only). Set to `1` to include answer tokens. Requires a positive `TOKENFLOW_PREFIX_TOKENS` when enabled.|
|`TOKENFLOW_PREFIX_SLOTS`|可用于活跃请求或空闲前缀的序列总数，默认等于执行槽数，不能超过 `TOKENFLOW_ENGINE_SLOTS`。|
|`TOKENFLOW_PREFIX_ALIGN`|默认 1，复用长度向下取整到 `TOKENFLOW_CHUNK_TOKENS` 指定的分块边界。仍需满足最少 32 个 token，例如分块为 31 时，从 62 个位置起可以命中。`0` 为[不对齐对照](../results/alignment/README.md)，可能改变输出。使用共享预算时单次处理量会变，对齐也不能保证批形状一致。|

淘汰策略只在空闲前缀超出可用位置预算时生效。同批请求仍按总复用量最大化分配槽位。`freq`、`density` 和 `decay` 统计最近 32 次带键访问，未命中也占一次，预览和无键请求不计入窗口。

- `lru` 优先淘汰最早退役的前缀。
- `freq` 优先淘汰窗口内同键命中次数最少的前缀。
- `density` 优先淘汰 `(1 + 窗口内同键累计复用块数) / 当前保留块数` 最小的前缀。每块包含 `prefix_alignment` 个位置。
- `decay` 先淘汰陈旧层（`warm=false`），再淘汰活跃和试用层（`warm=true`）。同层内优先淘汰加权密度最低的前缀。密度公式沿用 `density`，从最新访问往前每 8 次为一组，同键复用块数的权重依次为 8、4、2、1，常数 1 不加权。

同分时先淘汰最早退役的前缀，再选槽位编号最小者。

每次需要淘汰时，`decay` 都会重新分层。满足以下任一条件的前缀进入 `warm` 层。

- **活跃**。最近 8 次带键访问（含当前访问）中，同键至少实际复用过一次，前缀大小不限。
- **试用**。对齐后的保留长度不超过当前可用预算的一半（`<= allowed / 2`），且属于最近 4 次成功保留前缀的退役（`clock - age < 4`）。可用预算 `allowed` 取前缀上限与当前空闲 KV 位置数的较小值。退役时未保留前缀不会推进这个计数。

例如预算为 1024 时，首次出现的 768-token 前缀直接进入陈旧层。256-token 的一次性请求可以跨退役周期试用，但与近期命中的热点同层竞争时，仍可能因密度低而先被淘汰。

热点切换有滞后。旧热点通常要沉寂约 8 次带键访问，且试用期已过，才会降入陈旧层。此前新热点可能连续未命中。若扫描期间热点也停访这么久，同样可能被淘汰。

需要同时保留更多会话时，可以预留 8 个序列编号，同时执行的请求仍为 4 条。这个命令不会改变 8192 个位置的总预算。

~~~bash
TOKENFLOW_ENGINE_SLOTS=8 TOKENFLOW_PREFIX_SLOTS=8 TOKENFLOW_PREFIX_TOKENS=4096 bash tools/serve.sh 8097 fcfs
~~~

With `TOKENFLOW_PREFIX_GENERATED=1`, a completed request with a cache key can retain answer tokens already fed back into the model. The final sample never enters KV, whether it is EOS or the last visible token at `max_tokens`. Check `/metrics` for `prefix_generated`. When enabled, the final SSE event with `tokenflow` reports `committed_answer_tokens` before alignment and budget limits. Requests without a key report zero.

Reusing decode KV can introduce small numerical differences compared with prefilling the same tokens again. Nearly tied logits can change the greedy choice. Longer prefixes can also increase evictions when sessions compete for space.

活动请求仍然全量预留，空闲项随时可回收。不能与依赖完整输入进度的 adaptive-peak、逐轮调度日志或步骤计时同时打开。启用前缀缓存时每条 SSE 的末帧额外返回 `reused_prompt_tokens`。输入长度 `prompt` 和用量中的 `prompt_tokens` 仍计完整输入。

监控中的 `reserved` 包含活动请求已写入和尚未写入的位置。`idle_prefix_tokens` 是额外的可回收位置，两项之和不超过逻辑预算。两项都反映位置数，不能换算成实际显存降幅。`prefix_lookups` 只统计带键并开始执行的请求，`prefix_hits` 统计其中命中的次数。用 `python3 tests/prefix_http.py` 可运行真实断连及回收验证。

### 有界前缀等待

在已开启前缀缓存的服务上设置 `TOKENFLOW_PREFIX_DEFER_MS=300`，允许带相同 `prompt_cache_key` 的追问在截止前等待前序完成，复用其前缀。等待上限 D 的单位为毫秒，范围 `0..1000`，默认 `0` 关闭。只支持 `fcfs`、固定 KV 预留和排队模式 `off` 或 `expire`。不能与 `adaptive`、`adaptive-peak`、逐轮调度日志、`TOKENFLOW_PROFILE` 或 `TOKENFLOW_PREFILL_TEST` 同时开启。

V1 和 V2 都支持固定分块（`TOKENFLOW_STEP_TOKENS=0`）。要同时启用有界等待和单轮共享预算，必须设置 `TOKENFLOW_PREFIX_DEFER_V2=1`，保留默认 `TOKENFLOW_CHUNK_TOKENS=64`，且共享预算不能低于执行槽数或高于引擎批上限。V1 与正数共享预算同时启用时，服务会拒绝启动。

~~~bash
TOKENFLOW_PREFIX_TOKENS=2048 TOKENFLOW_PREFIX_DEFER_MS=300 \
TOKENFLOW_PREFIX_DEFER_V2=1 TOKENFLOW_STEP_TOKENS=64 bash tools/serve.sh 8097 fcfs
~~~

共享预算下，服务先为同轮候选联合预览空闲前缀，再按实际的轮转规则分别模拟立即入批和等前序完成后入批。最后一轮预填充直接产生首个采样。两种场景都统计到前序结束且追问完成首次采样，以比较原有解码流的额外停顿。任一场景需要超过 128 轮时，不据此新建等待。

截止在调度轮次检查。前序若在同步批次结束后才释放追问，等待可能越过截止，超出量记在 `overrun_ms`。`/metrics` 增加 `prefix_defer_ms`、`prefix_deferred`、`prefix_defer_active`、`prefix_defer_timeout`、`prefix_defer_completed`、`prefix_defer_hits`、`prefix_defer_cancelled`、`prefix_defer_over_cap`、`prefix_defer_low_gain`、`prefix_defer_revised`。仅当开启且请求带有效会话键时，SSE 末帧 `tokenflow.prefix_defer_v1` 给出 `reason`、`defer_ms`、`overrun_ms`、`parent_hit`，有估时结果时另含 `remaining_ms`、`saving_ms`。

`TOKENFLOW_PREFIX_DEFER_V2=1` 开启拥塞感知有界等待，默认 `0`。仅在接近满槽（`active >= slots - 1`）且前序已进入解码阶段时，才启用同批外部性收益，并从主动等待起算一次性把上限放宽到 `2D`；进入后即使压力回落也不撤回这部分收益。`/metrics` 增加 `prefix_defer_v2`。v2 下 SSE 末帧 `tokenflow.prefix_defer_v1` 另含 `congestion_entered`，有估时结果时还含 `decision_width`、`decision_waiting`、`decode_jobs`、`parent_produced`、`parent_prefill_left`、`effective_saving_ms`、`budget_ms`。

运行 `python3 tests/prefix_defer_http.py` 可做真实 GPU 校验；离线单测为 `python3 tests/prefix_defer_test.py`。

## 慢客户端和断开

[写入额度](../src/write_window.hpp)从推理线程提交消息之前开始扣，直到写完或释放回调。每条连接最多允许 64 帧、256 KiB 未写完的正文，两项任一超限会关闭该连接。此时 SSE 可能已发出 HTTP 200，不能改成 429。整个服务的未写完帧数、正文总字节、累计超限次数分别是 `pending_frames`、`pending_bytes`、`write_overflows`。模型生成完成与客户端读完是两个事件。

有 Boost 头文件的 Linux 环境可单独测 HTTP，不需要 CUDA。测试使用真实 Asio 连接和模拟输出，覆盖停止阅读、队满、断连后复用。

~~~bash
cmake -S . -B build-http -G Ninja -DCMAKE_BUILD_TYPE=Release -DTOKENFLOW_SERVER=ON
cmake --build build-http -j2
ctest --test-dir build-http -R 'http_pressure|write_window' --output-on-failure
~~~

已编译 GPU 版且本机 18098 端口空闲时，可用 `python3 tests/lifecycle_http.py` 测 Qwen 在排队、分块预填充和解码阶段断开连接后的资源回收。该测试用单槽和 32 个 token 的单轮预算，结束后自动退出。
