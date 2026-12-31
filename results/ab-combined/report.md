# A+B+E3 全栈综合对照基准报告 / A+B+E3 Combined-Stack Benchmark Report

生成时间 / Generated: 2026-12-31 23:49:47 UTC
第四组淘汰策略 / Fourth-arm eviction policy: **E3 (Decay)** (`decay`, arm key `ABE_density`)

本报告与 `summary.json` 不包含任何提示词原文或模型输出原文；只保留统计、长度、耗时、吞吐、复用/淘汰/等待计数、SSE 事件字段与 SHA256 摘要。所有单项退化反例均原样列出，不预设全栈组合一定在所有指标上胜出。

## 运行配置 / Configuration

|项 Item|值 Value|
|---|---|
|schema|tokenflow-ab-combined-v1|
|输出目录 out|`build/ab-combined`|
|调度策略 policy|fcfs|
|KV 预算 budget|8192|
|slots / engine_slots / prefix_slots|4 / 6 / 6|
|chunk_tokens / prefix_alignment|64 / 64|
|prefix_tokens（紧预算）|2048|
|轮数 trials|2|
|一次性长回答 max_tokens|96|
|TPOT 达标阈值 T (ms)|35.000|
|第四组淘汰策略 fourth-arm prefix_evict|decay (E3 (Decay))|
|GPU|NVIDIA GeForce RTX 4070 Laptop GPU|

### 四组配置 / Arms

|组 Arm|prefix_generated (A)|prefix_defer_ms|prefix_defer_v2 (B)|step_tokens (B)|prefix_evict (E3)|说明 Description|
|---|---:|---:|---|---:|---|---|
|C1_base|False|0|False|0|lru|C1_base (input prefix cache)|
|A_only|True|0|False|0|lru|A_only (+generated-answer KV)|
|AB_lru|True|300|True|64|lru|AB_lru (A + defer_v2 + step=64, LRU)|
|ABE_density|True|300|True|64|decay|ABE_density (A + B + decay eviction)|

所有组固定 `fcfs`、`slots=4`、`prefix_slots=6`、`chunk_tokens=64`、`budget=8192`，每组使用独立服务实例避免跨组缓存与计数器残留。

### 确定性轮换顺序 / Deterministic arm rotation

|轮次 Trial|组顺序 Order|
|---|---|
|1|C1_base -> A_only -> AB_lru -> ABE_density|
|2|A_only -> AB_lru -> ABE_density -> C1_base|

## 复合负载设计 / Combined workload

- 固定历史：3 个高频多轮会话，每会话 3 轮，先在关闭缓存的实例上生成（请求 9 次，prompt tokens=6351，output tokens=216），随后四组回放完全相同的消息历史。 / Fixed histories are generated once with the cache off, then every arm replays the same messages.
- 背景流：2 条长解码流贯穿回放（每条 max_tokens=512），记录非空 SSE 间隔。
- 同键重叠追问：多轮轮次间穿插 3 组同键 parent/child 追问（parent 进入解码后发送 child），激发 Feature B V2 defer 与 parent_hit。
- 一次性长回答干扰：在多轮间隙并发插入 2 批 x 2 条一次性长回答请求（max_tokens=96），在紧预算 2048 下激发 Phase 3 E3 (Decay) 淘汰保护高频会话。
- 每次运行请求数：39。

## 1. 汇总指标 / Aggregate metrics

|组 Arm|成功/总请求|复用 reused|预填充 prefill|追问 TTFT P50|追问 TTFT P95|背景 SSE P95|背景 SSE P99|TPOT 达标吞吐|总吞吐|淘汰 evictions|回退 fallbacks|parent_hit|等待落空|peak_step_tokens|SHA256 与 C1_base 一致率|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|C1_base|78/78|8,832|44,770|288.46|291.68|22.41|31.62|107.109|107.109|46|0|0 / 0.0000|0|128|100.0% (78/78)|
|A_only|78/78|6,144|47,458|293.20|302.42|22.71|36.95|103.895|103.895|52|0|0 / 0.0000|0|128|100.0% (78/78)|
|AB_lru|78/78|9,728|43,874|123.90|129.85|21.35|27.63|106.020|106.020|50|0|4 / 0.6667|0|64|100.0% (78/78)|
|ABE_density|78/78|18,560|35,042|127.03|134.35|21.34|36.31|113.257|113.257|34|0|4 / 0.6667|0|64|100.0% (78/78)|

说明：TPOT 达标吞吐 = 成功请求中 `tpot_ms <= T` 且可见输出 token >= 2 的可见 token 总量 / 整段墙钟时间；不足 2 个可见 token 的请求不计入达标。背景 SSE 间隔为背景流非空文本增量的相邻时间差 P95/P99。 `parent_hit_rate` 以追问请求数为分母（无追问时退回 defer 事件数）。 `wait_fallthrough_total = prefix_defer_timeout + prefix_defer_cancelled + prefix_defer_revised`。 `peak_step_tokens` 为诊断指标，不参与方向性退化判定。

## 2. 相对 C1_base 的增量与退化标记 / Deltas vs C1_base

|组 Arm|Δreused|Δprefill|Δ追问P50|Δ追问P95|Δ背景P95|Δ背景P99|ΔTPOT吞吐|Δ总吞吐|Δparent_hit|Δ等待落空|Δevictions|复用变化%|预填充变化%|退化指标数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|C1_base|0|0|0.00|0.00|0.00|0.00|0.000|0.000|0|0|0|0.0%|0.0%|0|
|A_only|-2688|+2688|+4.74|+10.73|+0.30|+5.33|-3.214|-3.214|0|0|+6|-30.4%|-6.0%|9|
|AB_lru|+896|-896|-164.56|-161.83|-1.07|-3.99|-1.089|-1.089|+4|0|+4|+10.1%|+2.0%|3|
|ABE_density|+9728|-9728|-161.43|-157.33|-1.08|+4.69|+6.148|+6.148|+4|0|-12|+110.1%|+21.7%|1|

说明：Δ = 候选 − C1_base；变化% 已按指标方向归一化，正值为改善、负值为退化。逐轮结果和各请求数值见 `summary.json`。

## 3. 逐轮结果 / Per-trial metrics

|轮次 Trial|组 Arm|复用 reused|预填充 prefill|追问 TTFT P50|追问 TTFT P95|背景 SSE P95|TPOT 达标吞吐|淘汰 evictions|parent_hit|等待落空|peak_step_tokens|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|C1_base|4,416|22,385|288.46|291.68|22.59|107.565|23|0|0|128|
|1|A_only|3,072|23,729|301.81|302.42|22.72|103.731|26|0|0|128|
|1|AB_lru|4,864|21,937|123.90|129.85|21.48|104.617|25|2|0|64|
|1|ABE_density|9,280|17,521|130.72|134.35|21.09|111.388|17|2|0|64|
|2|C1_base|4,416|22,385|289.03|290.38|22.22|106.656|23|0|0|128|
|2|A_only|3,072|23,729|293.20|294.98|22.71|104.059|26|0|0|128|
|2|AB_lru|4,864|21,937|127.84|128.26|21.28|107.460|25|2|0|64|
|2|ABE_density|9,280|17,521|127.03|127.88|21.50|115.189|17|2|0|64|

## 4. 输出 SHA256 一致率 / Output SHA256 agreement

|组 Arm|与同轮 C1_base 一致|比较请求数|一致率|与固定历史参考一致|参考比较数|固定参考一致率|
|---|---:|---:|---:|---:|---:|---:|
|C1_base|78|78|100.0%|54|54|100.0%|
|A_only|78|78|100.0%|54|54|100.0%|
|AB_lru|78|78|100.0%|54|54|100.0%|
|ABE_density|78|78|100.0%|54|54|100.0%|

说明：与 C1_base 一致率按同轮同 `uid` 请求比较；候选失败或缺少摘要时计入不一致。固定历史参考一致率为热点会话回放输出与 A0 生成时参考摘要的对比。贪心解码在缓存复用与重新预填充之间可能存在浮点归约差异，因此如实记录而不强行要求 100%。

## 5. 退化反例清单（全部保留） / Honest counterexamples

- 反例条目总数：38（metric_regression=38, wait_fallthrough=0, request_failure=0）。
- 判定方向：reused / throughput / parent_hit 越高越好；prefill、TTFT、背景 SSE 间隔、淘汰/回退、等待落空、失败数越低越好。`peak_step_tokens` 为诊断字段，不参与此清单。

|范围 Scope|轮次 Trial|组 Arm|指标 Metric|方向 Direction|C1_base 值|候选值|差值 Delta|变化% Reduction|
|---|---:|---|---|---|---:|---:|---:|---:|
|aggregate|n/a|A_only|复用 prompt tokens 总量|higher_is_better|8832|6144|-2688.00|-30.4%|
|aggregate|n/a|A_only|预填充 tokens 总量|lower_is_better|44770|47458|+2688.00|-6.0%|
|aggregate|n/a|A_only|追问客户端 TTFT P50 (ms)|lower_is_better|288.46|293.20|+4.74|-1.6%|
|aggregate|n/a|A_only|追问客户端 TTFT P95 (ms)|lower_is_better|291.68|302.42|+10.73|-3.7%|
|aggregate|n/a|A_only|背景解码流 SSE 间隔 P95 (ms)|lower_is_better|22.41|22.71|+0.30|-1.3%|
|aggregate|n/a|A_only|背景解码流 SSE 间隔 P99 (ms)|lower_is_better|31.62|36.95|+5.33|-16.9%|
|aggregate|n/a|A_only|TPOT 达标吞吐 (tok/s)|higher_is_better|107.1089|103.8948|-3.2141|-3.0%|
|aggregate|n/a|A_only|总输出吞吐 (tok/s)|higher_is_better|107.1089|103.8948|-3.2141|-3.0%|
|aggregate|n/a|A_only|prefix_evictions|lower_is_better|46|52|+6.00|-13.0%|
|aggregate|n/a|AB_lru|TPOT 达标吞吐 (tok/s)|higher_is_better|107.1089|106.0197|-1.0892|-1.0%|
|aggregate|n/a|AB_lru|总输出吞吐 (tok/s)|higher_is_better|107.1089|106.0197|-1.0892|-1.0%|
|aggregate|n/a|AB_lru|prefix_evictions|lower_is_better|46|50|+4.00|-8.7%|
|aggregate|n/a|ABE_density|背景解码流 SSE 间隔 P99 (ms)|lower_is_better|31.62|36.31|+4.69|-14.8%|
|trial|1|A_only|复用 prompt tokens 总量|higher_is_better|4416|3072|-1344.00|-30.4%|
|trial|1|A_only|预填充 tokens 总量|lower_is_better|22385|23729|+1344.00|-6.0%|
|trial|1|A_only|追问客户端 TTFT P50 (ms)|lower_is_better|288.46|301.81|+13.35|-4.6%|
|trial|1|A_only|追问客户端 TTFT P95 (ms)|lower_is_better|291.68|302.42|+10.73|-3.7%|
|trial|1|A_only|背景解码流 SSE 间隔 P95 (ms)|lower_is_better|22.59|22.72|+0.13|-0.6%|
|trial|1|A_only|背景解码流 SSE 间隔 P99 (ms)|lower_is_better|24.83|36.32|+11.48|-46.3%|
|trial|1|A_only|TPOT 达标吞吐 (tok/s)|higher_is_better|107.5652|103.7312|-3.8340|-3.6%|
|trial|1|A_only|总输出吞吐 (tok/s)|higher_is_better|107.5652|103.7312|-3.8340|-3.6%|
|trial|1|A_only|prefix_evictions|lower_is_better|23|26|+3.00|-13.0%|
|trial|1|AB_lru|背景解码流 SSE 间隔 P99 (ms)|lower_is_better|24.83|30.64|+5.80|-23.4%|
|trial|1|AB_lru|TPOT 达标吞吐 (tok/s)|higher_is_better|107.5652|104.6171|-2.9481|-2.7%|
|trial|1|AB_lru|总输出吞吐 (tok/s)|higher_is_better|107.5652|104.6171|-2.9481|-2.7%|
|trial|1|AB_lru|prefix_evictions|lower_is_better|23|25|+2.00|-8.7%|
|trial|1|ABE_density|背景解码流 SSE 间隔 P99 (ms)|lower_is_better|24.83|37.86|+13.03|-52.5%|
|trial|2|A_only|复用 prompt tokens 总量|higher_is_better|4416|3072|-1344.00|-30.4%|
|trial|2|A_only|预填充 tokens 总量|lower_is_better|22385|23729|+1344.00|-6.0%|
|trial|2|A_only|追问客户端 TTFT P50 (ms)|lower_is_better|289.03|293.20|+4.17|-1.4%|
|trial|2|A_only|追问客户端 TTFT P95 (ms)|lower_is_better|290.38|294.98|+4.60|-1.6%|
|trial|2|A_only|背景解码流 SSE 间隔 P95 (ms)|lower_is_better|22.22|22.71|+0.50|-2.2%|
|trial|2|A_only|背景解码流 SSE 间隔 P99 (ms)|lower_is_better|33.43|39.59|+6.16|-18.4%|
|trial|2|A_only|TPOT 达标吞吐 (tok/s)|higher_is_better|106.6565|104.0589|-2.5976|-2.4%|
|trial|2|A_only|总输出吞吐 (tok/s)|higher_is_better|106.6565|104.0589|-2.5976|-2.4%|
|trial|2|A_only|prefix_evictions|lower_is_better|23|26|+3.00|-13.0%|
|trial|2|AB_lru|prefix_evictions|lower_is_better|23|25|+2.00|-8.7%|
|trial|2|ABE_density|背景解码流 SSE 间隔 P99 (ms)|lower_is_better|33.43|36.31|+2.88|-8.6%|

### 等待落空 / Wait fallthrough

- 本次数据未记录到 timeout/cancelled/revised 等待落空。

### 超时与失败请求 / Failures

- 本次数据未记录到超时或失败请求。

## 6. 校验与复算 / Validation and reproduction

- 每组启动后校验 `/metrics` 的 policy、kv_budget、slots、engine_slots、prefix_limit、prefix_slots、chunk_tokens、step_token_budget、prefix_defer_ms、prefix_defer_v2、prefix_generated、prefix_evict 与预期一致。
- 每条固定历史生成请求校验 `ok==True`、`status==200`、`reused_prompt_tokens==0`、`prefill_tokens == prompt - reused`。
- 每次运行结束后 `wait_idle` 校验后台与前台请求全部收敛，并记录 `defer_conservation_ok`（退出计数守恒）。
- 复算命令：

~~~bash
python3 tools/ab_combined_bench.py --out build/ab-combined --trials 2 --prefix-tokens 2048 --max-tokens 96 --tpot-target-ms 35.0 --evict-policy decay
~~~

- 绘图命令：

~~~bash
python3 tools/plot_ab_combined.py build/ab-combined
~~~

- 离线 `--self-test` 与 `py_compile` 不启动 GPU 服务；真实运行按 `docs/usage.md` 准备模型与 `build/tokenflow`。
- 详细逐请求数值、SSE 间隔数组、SSE 事件字段和全部反例条目见 `summary.json`；其中不含提示词或模型回复原文。
