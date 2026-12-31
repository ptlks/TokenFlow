# 实验记录

可直接阅读每个实验的 Markdown 说明。交互图需要将仓库下载到本地，用浏览器打开 HTML 文件。

- [追问要等上一条回答收完吗](../results/followup/README.md)在 8 槽下对照两种客户端发送时序，从原计划时刻开始计算首字延迟。
- [A+B+E3 全栈综合对照](../results/ab-combined/report.md)在紧预算（`prefix_tokens=2048`）多轮对话 + 背景解码流 + 同键重叠追问 + 一次性长回答干扰下对比 `C1_base`、`A_only`、`AB_lru`、`ABE_decay`。单开回答 KV 配合 LRU 总复用下降 30.4%，全栈 `A+B+E3` 将复用提升 110.1%（`8,832 → 18,560`）、追问 P95 从 `291.7 ms` 降至 `134.4 ms`、TPOT 达标吞吐升至 `113.3 tok/s`，312/312 输出 SHA256 一致；背景流 P99 略升至 `36.3 ms`。
- [多会话成本感知缓存淘汰四策略对照](../results/prefix-evict/report.md)在 `1024 / 4096` 两档预算下固定历史对比 `lru`、`freq`、`density`、`decay`。`budget=1024` 下 `freq/density` 抗长回答污染复用 +40.0%，但在热点骤变发生自淘汰锁死（`7680 → 2304`）；`decay` 拉回至 `6656` 并获得总复用最高与淘汰最少，因仍低于 `lru` 13.3% 未过 10% 退化守门，默认保持 `lru`。
- [前缀等待与共享预填充预算 2×2 双因素对照](../results/step-defer/report.md)通过 3 轮均衡 `B0/B1/B2/B3` 测量交互效应 `(B3-B2)-(B1-B0)`：`B3` 背景流 P95 最低（`22.13 ms`）、追问 P95 降至 `135.43 ms`（−60.1%）、TPOT 达标吞吐最高（`156.59 tok/s`），同时保留背景 P99 略升及无共享前缀反例下共享预算吞吐低 5–7% 的记录。
- [多轮对话生成回答 KV 延续对照](../results/prefix-generated/report.md)对比 `A0 (关闭)`、`A1 (仅输入)`、`A2 (输入+已提交回答)` 的固定历史与闭环多轮回放。正常预算下 36/36 贪心输出 SHA256 100% 一致，第 2–3 轮追问平均首字 `133.4 → 61.2 → 32.4 ms`；紧预算轮询反例下 `A2` 总复用由 `576` 跌至 `0`，直接引出缓存淘汰研究。
- [有界前缀等待能让追问快多少](../results/defer/README.md)在 8 槽下把等待放到服务端，同一 4 轮到达计划中无需客户端等待。追问首字 P95 从 `1308.5 / 860.3 ms` 降至 `805.1 ms`，27 次主动等待中 26 次前序完成释放并全部命中（26/26）、1 次修正释放；第 3 轮 index=20 仍有反例，全体 192 条达标 `114/192` 略低于 `serial` 的 `121/192`。
- [增加执行槽，首字和后续出字会怎样](../results/width/README.md)固定 8 个序列编号，对照 4、6、8 个活跃请求上限。可以调整首字和输出间隔目标，逐条查看达标情况。
- [首段回答还没出来，时间花在哪里](../results/timing/README.md)把同一个请求拆成分词前、分词、排队和执行到首段文本四段，分别查看全部请求和最慢的 5%。
- [并发追问时还能命中缓存吗](../results/history/README.md)比较同一到达计划下的命中率、首字延迟、达标吞吐和重复运行时的文本差异。

- [前缀该保留到哪里](../results/alignment/README.md)逐条检查缓存命中前后生成文本是否相同。[首次测量](../results/prefix/README.md)保留了发现输出差异时的记录。
- [每条固定 31 和全批共享 64 的对照](../results/allocation/README.md)用逐轮记录复核每个请求实际拿到的位置。
- [长输入对正在生成的回答有什么影响](../results/prefill/README.md)同时记录背景流最长停顿和新输入首字延迟。
- [固定并发，改变执行槽上限](../results/profile/README.md)分开测量调度、模型调用和采样耗时。
- [改变 KV 预算](../results/sweep/README.md)与[按同时占用峰值预留](../results/peak/README.md)都按输出上限拆开统计。


- [第 49 条为什么没跑上](../results/dispatch/README.md)原本预计等 249 毫秒，结果等到两秒超时。打开[逐条回放](../results/dispatch/index.html)，可以看到后来三条都超过了它，只有一条拿走了它能用的空位。

- [保护已经让过一次的请求](../results/turns/README.md)后，用[四批新问题](../results/replications/README.md)复测。640 个 KV 位置、每秒 6 条，两秒内收到首字且完成的请求从 179/288 增至 190/288。完成请求的平均总耗时从 1.78 秒升到 1.83 秒。两边都有[68 条输出上限为 256 的请求排队超时](../results/blocking/README.md)。

- [多试排 32 次有用吗](../results/scenarios/README.md)在 72 个新问题上比较了两种预测。新规则在观测组少误判了 11 次，也漏掉了另外 12 次实际超时。打开[图表](../results/scenarios/index.html)可以逐条看它改变了哪些判断。

- [排队超过两秒怎么办](../results/admission/README.md)比较了不限时、到期拒绝和预测准入。每秒 6 条时，不限时和预测准入分别有 43 和 85 条在两秒内收到首字并最终完成。把[图表](../results/admission/index.html)里的首字目标拖到八秒，结果变成了 102 和 87 条。

- [持续发送请求](../results/arrival/README.md)时，每秒 2.75 条仍然全部成功，但首字 P95 已经超过 1 秒。把速率提高到每秒 6 条，[队列](../results/arrival/queue.svg)很快就满了。

- [短请求先跑，长请求要多等多久](../results/mixed/README.md)用 120 条新问题对比 5 种策略。和 FCFS 相比，`adaptive` 平均完成时间缩短了 7.7%，完成 P95 却增加了 9.0%。在[离线图表](../results/mixed/index.html)里选第 1 轮第 2 批，能看到第 33 条在 SJF 下被超过 13 次。

- [固定服务时间的回放](../results/controlled/README.md)用同一批实测记录比较 45 组配置。只改插队上限、等待保护阈值和估时方法，能单独看排队顺序的影响。

- [与 llama-server 的对照](../results/serving/README.md)使用相同的模型、聊天模板实现、4 个执行槽和 8192 个 KV 位置，用同一个客户端交替压测两个服务。下载[离线图表](../results/serving/index.html)可按批次比较同一条请求的首字和完成时间。

- [限制插队次数的对照实验](../results/budget/README.md)里，第 54 个问题被后面的请求超过了 16 次。用 [交互图](../results/budget/budget.html) 切换 `fit` 和 `bounded`，可以看到给插队次数设上限后，哪些人提前拿到首字，哪些人要多等一会儿。

- [OpenAssistant 对话压测](../results/dialogue/README.md)选了 120 条中英文首问。最长的输入只有 138 个 token，4 个并发槽都占满了，KV 缓存还有空余。这组数据主要看并发数对首字延迟的影响。[交互图表](../results/dialogue/index.html)下载后可直接用浏览器打开。
- [长输入测试](../results/warm/summary.md)专门测回填。队首请求暂时放不下时，调度器可以让后面占用更小的请求先跑。压力测试里，`cooldown` 比 `guarded` 少回填了两次。队首平均少等了 549 ms，后面那条请求平均晚了 688 ms 才收到第一个字。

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

也可以直接用仓库里的数据复算表格，运行 `python3 tools/report.py results/warm`。

</details>
