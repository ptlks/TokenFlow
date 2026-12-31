# TOKENFLOW_PREFIX_GENERATED 三组对比报告 / A0 A1 A2 Benchmark Report

生成时间 / Generated: 2026-12-31 21:57:11 UTC

本报告只包含统计、长度、复用增量、客户端首字 TTFT、输出 SHA256 一致率/第一个差异字符位置以及淘汰/回退计数，不包含任何提示词或模型回复原文。 / No prompt or model reply text is exported; only statistics, lengths, reused-token deltas, client TTFT, output SHA256 agreement, first-diff positions and cache eviction/fallback counters are included.

## 运行配置 / Configuration

|项 Item|值 Value|
|---|---|
|策略 policy|fcfs|
|会话数 sessions × 轮数 turns|6 × 3|
|slots（主组 main）|1|
|prefix_tokens|4096|
|max_tokens|128|
|chunk_tokens / prefix_alignment|64 / 64|
|压力反例 pressure|slots=2, prefix_slots=4, prefix_tokens=1024, sessions=4, 轮询 round-robin|
|GPU|{'name': 'NVIDIA GeForce RTX 4070 Laptop GPU', 'driver_version': '617.42', 'memory.used': '0', 'temperature.gpu': '49'}|

三组定义：`A0` 关闭前缀缓存；`A1` 仅缓存输入前缀（prompt-only）；`A2` 同时缓存已送入模型的生成回答 KV（prompt + generated KV）。 / Arms: A0 cache off, A1 prompt-only cache, A2 prompt + generated KV.

## 1. 固定历史回放 / Fixed-history replay

先用 A0 生成所有会话的三轮真实回答作为固定历史，再在 A0/A1/A2 上以完全相同的历史逐轮回放。每轮指标来自相同提示序列，可直接对比。 / A0 first generates fixed three-turn histories; A0/A1/A2 then replay the exact same histories turn by turn.

### 逐轮汇总 / Per-turn summary

|组 Arm|轮 Turn|n|复用均值 mean reused|预填充均值 mean prefill|首字均值 mean TTFT ms|首字 P95 P95 TTFT ms|与 A0 一致率 vs A0|历史一致率 history vs A0|分叉数 divergences|淘汰 evictions|回退 fallbacks|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A0 off|1|6|0.00|258.67|194.16|787.15|100.0%|100.0%|0|0|0|
|A0 off|2|6|0.00|411.50|112.47|131.61|100.0%|100.0%|0|0|0|
|A0 off|3|6|0.00|574.67|154.31|177.33|100.0%|100.0%|0|0|0|
|A1 prompt_only|1|6|0.00|258.67|199.14|810.12|100.0%|100.0%|0|5|0|
|A1 prompt_only|2|6|224.00|187.50|62.12|70.11|100.0%|100.0%|0|0|0|
|A1 prompt_only|3|6|384.00|190.67|60.24|67.77|100.0%|100.0%|0|0|0|
|A2 prompt_plus_gen|1|6|0.00|258.67|178.49|694.44|100.0%|100.0%|0|5|0|
|A2 prompt_plus_gen|2|6|330.67|80.83|36.17|41.17|100.0%|100.0%|0|0|0|
|A2 prompt_plus_gen|3|6|512.00|62.67|28.65|44.17|100.0%|100.0%|0|0|0|

### A2 − A1 增量 / A2 minus A1 deltas

|轮 Turn|复用总增量 Δreused total|复用均值增量 Δreused mean|预填充均值增量 Δprefill mean|首字均值增量 ΔTTFT mean ms|首字 P95 增量 ΔTTFT P95 ms|
|---|---:|---:|---:|---:|---:|
|1|0|0.00|0.00|-20.65|-115.68|
|2|640|106.67|-106.67|-25.95|-28.93|
|3|768|128.00|-128.00|-31.59|-23.60|
|all|1408|78.22|-78.22|-26.06|-115.68|

### 输出 SHA256 一致性 / Output consistency vs A0

- 分组统计 / by arm: A0: 18/18 (100.0%), divergences=0; A1: 18/18 (100.0%), divergences=0; A2: 18/18 (100.0%), divergences=0
- 无分叉 / none

## 2. 真实闭环多轮 / Closed-loop multi-turn

每组使用自己上一轮实际生成的回答继续下一轮追问。输出可能因回答路径不同而自然分叉；表中同时给出历史哈希一致率，便于区分历史变化与解码态 KV 的浮点差异。 / Each arm continues from its own previous reply; history agreement with A0 is reported alongside output agreement.

### 逐轮汇总 / Per-turn summary

|组 Arm|轮 Turn|n|复用均值 mean reused|预填充均值 mean prefill|首字均值 mean TTFT ms|首字 P95 P95 TTFT ms|与 A0 一致率 vs A0|历史一致率 history vs A0|分叉数 divergences|淘汰 evictions|回退 fallbacks|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A0 off|1|6|0.00|258.67|150.66|529.53|100.0%|100.0%|0|0|0|
|A0 off|2|6|0.00|411.50|109.89|126.17|100.0%|100.0%|0|0|0|
|A0 off|3|6|0.00|574.67|151.74|182.23|100.0%|100.0%|0|0|0|
|A1 prompt_only|1|6|0.00|258.67|197.39|789.01|100.0%|100.0%|0|5|0|
|A1 prompt_only|2|6|224.00|187.50|61.91|70.05|100.0%|100.0%|0|0|0|
|A1 prompt_only|3|6|384.00|190.67|59.06|68.97|100.0%|100.0%|0|0|0|
|A2 prompt_plus_gen|1|6|0.00|258.67|175.69|662.65|100.0%|100.0%|0|5|0|
|A2 prompt_plus_gen|2|6|330.67|80.83|39.70|49.94|100.0%|100.0%|0|0|0|
|A2 prompt_plus_gen|3|6|512.00|62.67|29.06|45.40|100.0%|100.0%|0|0|0|

### A2 − A1 增量 / A2 minus A1 deltas

|轮 Turn|复用总增量 Δreused total|复用均值增量 Δreused mean|预填充均值增量 Δprefill mean|首字均值增量 ΔTTFT mean ms|首字 P95 增量 ΔTTFT P95 ms|
|---|---:|---:|---:|---:|---:|
|1|0|0.00|0.00|-21.69|-126.36|
|2|640|106.67|-106.67|-22.21|-20.11|
|3|768|128.00|-128.00|-30.00|-23.57|
|all|1408|78.22|-78.22|-24.64|-126.36|

### 输出与历史一致性 / Output and history consistency vs A0

- 无分叉 / none

## 3. 高淘汰压力反例组 / Eviction-pressure counterexample

配置为 `slots=2`、`prefix_slots=4`、小 `prefix_tokens` 预算，多个会话按轮次轮询，使 A2 保留更长的回答 KV 时更早挤出其他会话的空闲缓存。 / slots=2, prefix_slots=4, a small prefix budget and round-robin session rotation; longer A2 entries can evict other sessions' idle KV earlier.

压力组配置 / Pressure config: slots=2, prefix_slots=4, prefix_tokens=1024, sessions=4, turns=3, order=round_robin

### 逐轮汇总 / Per-turn summary

|组 Arm|轮 Turn|n|复用均值 mean reused|预填充均值 mean prefill|首字均值 mean TTFT ms|首字 P95 P95 TTFT ms|与 A0 一致率 vs A0|历史一致率 history vs A0|分叉数 divergences|淘汰 evictions|回退 fallbacks|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A0 off|1|4|0.00|196.00|247.24|770.82|100.0%|100.0%|0|0|0|
|A0 off|2|4|0.00|357.00|104.25|110.22|100.0%|100.0%|0|0|0|
|A0 off|3|4|0.00|519.00|150.33|168.76|100.0%|100.0%|0|0|0|
|A1 prompt_only|1|4|0.00|196.00|233.33|696.50|100.0%|100.0%|0|0|0|
|A1 prompt_only|2|4|144.00|213.00|71.38|102.97|100.0%|100.0%|0|2|0|
|A1 prompt_only|3|4|0.00|519.00|148.20|161.03|100.0%|100.0%|0|5|0|
|A2 prompt_plus_gen|1|4|0.00|196.00|240.75|736.21|100.0%|100.0%|0|1|0|
|A2 prompt_plus_gen|2|4|0.00|357.00|99.00|102.05|100.0%|100.0%|0|5|0|
|A2 prompt_plus_gen|3|4|0.00|519.00|152.22|172.37|100.0%|100.0%|0|5|0|

### 反例结论（如实记录） / Honest counterexample finding

- 总复用 / total reused: A1=576, A2=0, Δ(A2−A1)=-576
- 平均首字 / mean TTFT ms: A1=150.97 ms, A2=163.99 ms, Δ(A2−A1)=13.02 ms
- 淘汰次数 / evictions: A1=7, A2=11, Δ(A2−A1)=4
- 观察 / observed: 复用退化 reuse_regressed=True，首字均值变慢 ttft_mean_increased=True，淘汰增加 evictions_increased=True
- 该反例组显示 A2 在本配置下出现总复用下降或首字退化。 / A2 regressed in this eviction-pressure configuration.

### 压力组输出一致性 / Pressure output consistency vs A0

- 无分叉 / none

## 校验与说明 / Validation notes

- 采集时逐条校验：`ok==True`、`status==200`、`prefix_generated` 与组别一致、`prefix_fallbacks==0`、`reused_prompt_tokens < prompt`、`prefill_tokens == prompt - reused_prompt_tokens`、A2 的 `committed_answer_tokens` 等于实际送入模型的回答 token 数并符合 `pos - prompt` 规则（长度截断时不包含最后采样但未送入模型的 token）。
- 客户端首字 `ttft_ms` 从请求发送计到收到首个非空文本增量。 / Client TTFT is measured from request send to first non-empty text delta.
- 贪心解码在复用解码态 KV 与重新预填充之间可能存在浮点归约差异，因此报告如实记录 SHA256 一致率与首个字符差异位置，不强行要求 100% 字节一致。 / Greedy text may diverge slightly between cached decode KV and re-prefill; agreement and first-diff positions are reported honestly.
- 复算 / reproduce:

~~~bash
python3 tools/prefix_generated_bench.py --out build/prefix-generated --sessions 6 --slots 1 --prefix-tokens 4096 --max-tokens 128
~~~
