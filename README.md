# TokenFlow

**[真实对话压测报告](results/dialogue/index.html)** · [指标 CSV](results/dialogue/summary.csv) · [数据口径与复现](results/dialogue/README.md)

下载后用浏览器打开 HTML，图表、筛选、明细导出无需联网。GitHub 文件预览只展示源码。

单卡大语言模型推理调度实验。当前实现包含 C++20 调度库、离线回放、llama.cpp 多序列探针和本地异步 SSE 推理服务。

## 在本机启动

从 WSL2 Ubuntu 进入仓库根目录。首次使用请先按下方「真实 GPU 探针」准备模型和运行库。Ubuntu 24.04 上可通过 libboost1.83-dev 获取 Beast、Asio 和 Boost.JSON 头文件，也可在配置 CMake 时传入 `-DBOOST_HEADERS=/path/to/include`。已编译服务的机器可以直接运行最后一行。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTOKENFLOW_GPU=ON -DTOKENFLOW_SERVER=ON
cmake --build build -j 3
ctest --test-dir build --output-on-failure
bash tools/serve.sh 8097 guarded
```

看到 Ready 后在另一 WSL 终端运行以下命令。只监听本机回环地址，Ctrl+C 退出。切换策略需重新启动，可选 fcfs、sjf、hrrn、fit、fixed、guarded 或 cooldown。

```bash
curl -N http://127.0.0.1:8097/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"用两句话解释 KV Cache。"}],"max_tokens":96,"stream":true}'
curl http://127.0.0.1:8097/metrics
```

接口仅支持单条 user 文本、贪心生成，其他采样参数不生效。max_tokens 为 1–512，默认 128。输入限制 12000 字节，套用模板后输入与输出上限之和最多 4096 个位置。超出上下文返回 413，格式错误返回 400，最多接收 32 条未结束请求，超量返回 429。每个连接一次请求，SSE 以注释确认接收，以 [DONE] 结束。服务限本地实验使用，无鉴权。

网络线程异步读写，推理线程统一分词并管理 4 个物理序列槽。每轮最多接收 4 个新作业，每条预填充至多 64 个位置，每条解码推进一个位置。正常结束、取消与超时均归还预算；120 秒超时含排队。GET /metrics 返回进程级 JSON 计数，reserved 是逻辑预留位置，tokens 不含 EOS，calibrated 表示准入前已有足够同类完成样本的请求数。各计数单独更新，瞬时快照可能不完全同步。

在线估计按输入区间（≤256、≤1024、更长）和输出上限分组，保留最近 128 条成功请求的生成步数（含终止步）。只保留比已生成步数长的样本计算剩余长度。至少 20 个有效样本时取 P20/P50/P90，乘以对应批宽和阶段的实测平滑轮时。冷启动按最大长度排序，活跃任务缺少释放估计时只允许最小释放量仍足够的回填。分位数只覆盖生成长度的不确定性，轮时尚未拟合上下文长度与额外混批开销。

## 自动验证

### 在线预测与回填消融

在 WSL 的项目根目录执行。每次只启动一个实例，需保持 18098 端口空闲。以下命令会覆盖 build 内相应策略的记录。

```bash
python3 tools/warm.py --profile base --policies guarded fixed fcfs
python3 tools/warm.py --profile tight --policies fixed guarded fcfs
python3 tools/warm.py --profile tight --policies cooldown
python3 tools/warm.py --profile base --policies cooldown
python3 tools/report.py build
```

每组第一阶段用两档输入各 24 条短输出请求校准。第二阶段连续发出 6 批，每批 4 条，间隔 25 ms，批间等待上一批排空。第 1 批第四条要求仅回答 42，第 2–5 批改为逐行计数，第 6 批恢复。第三条是被容量挡住的队首，第四条是潜在回填项。压力场景增大第二、三条输入并缩短第四条输入，让预计完成窗口更宽，但让回填项多占用一段时间时更容易挡住第三条。每批相同的前缀只用于控制长度，不能代表自然业务流量。

fixed 将预测安全余量固定在 0.2，guarded 从 0.2 开始，根据阻塞记录调整。首次运行原始数据见 [实验记录](results/warm/summary.md)，用 `python3 tools/report.py results/warm` 复算。报告对同一批次的模型实际输入和输出长度做交叉检查。样本不足以评估 P99 和统计显著性。

最后一个带 finish_reason 的 SSE 事件包含 tokenflow 字段。wait_ms 从服务端收齐请求算到首次获得槽位，service_ms 从获得槽位算到生成结束。estimate_ms 和 upper_ms 是入队时的典型及高分位耗时估算，upper_ms 的 0 表示尚未校准。tokens 不含 EOS，当至少生成 2 个非终止 Token 时返回 tpot_ms。客户端 TTFT 另按接收到第一段非空文本的时间计算。GET /metrics 的 margin 是当前回填安全余量。

### 冒烟测试

在没有其他客户端的独立实例上运行 `python3 tests/http_smoke.py 8097`，检查中文流、8 路并发、拒绝、断连、槽位复用及预测器启用。运行 `python3 tools/compare.py` 可在 18098 端口依次启动、预热、验证并关闭三种策略，覆盖 build/compare.jsonl。每组按 25 ms 间隔发出四条重复词构成的请求，记录首次非空文本、总耗时和实际发送偏差。该脚本用于复现机制，不用于估计长尾分位数。

## 无 GPU 验证

在 WSL2 Ubuntu 24.04 的 TokenFlow 目录运行。依赖 CMake 3.22+、Ninja 与 C++20 编译器。

```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu
ctest --test-dir build-cpu --output-on-failure
build-cpu/replay traces/pressure.tsv
```

输入按到达顺序排列，每行依次为唯一正整数 ID、到达轮、输入长度、最大输出、预计耗时、早释放估计、晚完成估计、实际持续轮数。最后一列只供回放器产生完成事件。回放器假设各任务持续轮数不受同批请求影响，因此不能用模拟轮数报告 GPU 延迟。样例为两轮刻意构造的预测失误。

调度库只接收已到达的请求，每次 step 前先移除完成或取消的请求，更新仍在运行任务的剩余早释放估计。每条请求预留输入加最大输出，结束前不归还。基线包括严格 FCFS、可容纳集合上的 SJF 和 HRRN、扫描到首个可容纳请求的 fit。fixed 与 feedback 使用相同保护约束，区别在于是否用过去的容量阻塞调整安全余量。

队首受阻且存在可放入候选时记录机会。回填时记录原活跃集合，随后每轮比较真实剩余容量与只保留原集合时的剩余容量。仅参考账本能接纳队首时记录额外阻塞。该量不包含混批计算减速。跳过次数上限 4，等待上限 2000 个时钟单位，最多向后看 16 个位置。未实现跨负载校准、批次干扰模型和无回填时的余量恢复。

## 真实 GPU 探针

固定 [llama.cpp b13689](https://github.com/ggml-org/llama.cpp/releases/tag/b13689) 的 Ubuntu x64 CUDA 12.8 版本。需要 WSL 能运行 nvidia-smi、Python 3.12 与 curl。下载内容均放在项目内的 .local，目录不进入版本控制。已经准备好依赖时直接执行最后一行。

```bash
python3 tools/bootstrap.py
curl -fL -C - -o .local/qwen.gguf.part https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
echo "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d  .local/qwen.gguf.part" | sha256sum -c - && mv -n .local/qwen.gguf.part .local/qwen.gguf
bash tools/probe.sh
```

本机使用 [Qwen 官方权重](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/main/qwen2.5-3b-instruct-q4_k_m.gguf) 的镜像副本。若已获取 release.json 和头文件而 GitHub 运行库下载失败，可单独用 tools/runtime.py 获取经过 PyPI 校验的 NVIDIA wheel。tools/ranges.py --engine-only 支持从已有分片补全引擎。不要在同一目录同时运行多个下载器。

探针使用一个上下文、每条流唯一序列 ID、独立位置和无状态贪心采样。前五组依次为短输入、长输入、并发、并发中取消长输入、复用已释放槽。比较完整输出 Token ID；差异需进一步排查浮点数值或序列隔离。若单序列上限允许，另用重复 Token 构造四请求，比较 FCFS 与 fit 的准入行为。这里按槽位固定请求 ID，尚未实现通用动态槽池。

build/engine.log 保存引擎日志，build/probe.log 保存每次探针的最新结果。first_ms 是本地批次启动至首次采样，包含等待时间，未经过网络；end_ms 是释放槽后的时间。合成输入、单次运行及不同预热状态不能用于比较正式吞吐和尾延迟。
