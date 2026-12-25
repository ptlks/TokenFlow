# TokenFlow 真实首问压测

[交互报告](index.html) · [指标汇总](summary.csv)

## 本次结果

共 960 条计分请求，另有 96 条预热。计分请求复用同一组 120 条真实首问，全部返回完整 SSE 结束标记。达到输出上限也算传输成功，不能等同于回答完整。

|FCFS 输出上限|每批请求|首字 P95|排队 P95|完成 P95|输出 Token/s|达到上限|
|---:|---:|---:|---:|---:|---:|---:|
|48|8|0.63 s|0.61 s|1.18 s|304.4|101/120|
|48|24|2.83 s|2.80 s|3.32 s|309.0|101/120|
|256|8|3.07 s|3.05 s|5.81 s|273.3|67/120|
|256|24|11.92 s|11.88 s|14.22 s|323.1|73/120|

**主要瓶颈是等待可用槽位。** 48 Token 上限下 FCFS 从 8 路到 24 路，平均单 Token 间隔约 11.8–11.9 ms，首字尾延迟却明显上升。提高输出上限时，长回答占用槽位更久，等待也进一步增加。

**这组输入无法检验冷却策略。** 样本套用模板后输入最长 138 Token。即使 4 条请求都按 256 个输出位置预留，最多占 4 × (138 + 256) = 1576 个位置，远低于 8192 的池容量。因此模型会遇到槽满排队，但不可能在有空槽时因 KV 预算不足挡住队首。3 种策略的微小差异不能解释为回填收益。后续应另行采集长上下文真实数据，或明确标注缩小逻辑池的受控实验。

## 数据与使用范围

使用 [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) 的 [ready messages 快照](https://huggingface.co/datasets/OpenAssistant/oasst1/blob/main/2023-04-12_oasst_ready.messages.jsonl.gz)，数据集许可 Apache-2.0。原始压缩文件来自 Hugging Face 镜像，按官方 SHA-256 校验。源数据保存在本地忽略目录。实验记录仅含消息 ID、语言和性能数据，不保留对话内容、用户标识或模型回答。

采样器在审核通过、未删除、非合成的根用户消息中去重，排除带有隐私、垃圾、暴力等风险标注的消息，输入 UTF-8 不超过 7500 字节。使用 Python 3.12、固定种子 202612。每种语言抽 72 条，其中 12 条用于预热，60 条用于测试。中英文平衡采样不代表原始语种比例。真实的是首问文本，并发到达时间由实验构造，不含多轮历史。

## 测试条件

单台 RTX 4070 Laptop 8 GB，WSL2 Ubuntu 24.04，llama.cpp b13689，Qwen2.5-3B-Instruct Q4_K_M，贪心采样，8192 个统一 KV 位置，4 个活跃槽，每序列每轮最多预填充 64 个位置。每个策略和输出上限组合重启进程，预热 24 条请求，按同一顺序先测 8 路（15 批）、再测 24 路（5 批）。每批按同一目标时刻发送，排空后再发下一批。两档之间沿用预测历史，不能当作相互独立的重复试验。

- 客户端首字为首个非空 SSE 内容，完成时间截至 [DONE]。服务端准入等待含分词。TPOT 先在单条请求内计算相邻输出 Token 的平均间隔，再跨至少生成两个 Token 的请求统计。
- 每秒请求数和输出 Token 数分别用成功请求数和实际非 EOS 输出量除以所有批次首发至末次完成的时长之和。不含模型加载、预热或批间间隔。时间线以每条请求自己的服务端时间为零点。
- P95、P99 取升序后第 ceil(n × p) 个数。每格 120 条，P99 仅为第二慢的观测。各组合只跑一次，固定执行顺序、GPU 温度、功耗和输出长度差异均可能影响结果。不能据此宣称算法显著领先。
- peak 是该进程迄今活跃槽的最大值，包含预热。opportunities 是有空槽、队首容量不足且有后续可容纳请求的调度轮次数，和客户端排队次数不同。

## 复现

在 WSL 内的 TokenFlow 根目录按照主 README 编译服务。测试用端口 18098，脚本会自行启动和关闭实例。已有 .local/oasst.gz 时跳过下载。对话数据校验失败时会停止。

```bash
curl -fL https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz -o .local/oasst.gz
python3 tools/dialogue.py
python3 tools/dialogue.py --policies fcfs --limit 256
python3 tools/dashboard.py --extended
```

新报告位于 build/dashboard。复算已存档的报告只需运行 `python3 tools/dashboard.py --extended --source results/dialogue --out build/recheck`。原始日志每行对应一个批次，按 index 匹配同一输入。
