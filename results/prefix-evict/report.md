# Phase 3 Prefix Eviction Benchmark / 成本感知前缀淘汰对照报告

生成时间 / Generated: 2026-12-31 23:50:58 UTC

本报告只包含统计、长度、复用/预填充计数、客户端首字 TTFT、淘汰/回退计数和输出 SHA256 一致率，不包含任何提示词或模型回复原文。固定历史先由关闭缓存的实例生成，随后 E0/E1/E2/E3 以完全相同的输入序列与访问顺序回放。 / No prompt or model reply text is exported; fixed histories are generated once with the cache off, then every policy replays the same input sequence and access order.

## 运行配置 / Configuration

|项 Item|值 Value|
|---|---|
|schema|tokenflow-prefix-evict-v1|
|策略 policies|E0=lru, E1=freq, E2=density, E3=decay|
|预算 budgets|1024, 4096 (tight=1024, loose=4096)|
|trial 数 / trials|2 (policy order: [['lru', 'freq', 'density', 'decay'], ['freq', 'density', 'decay', 'lru']])|
|slots / engine_slots / prefix_slots|2 / 6 / 6|
|chunk_tokens / prefix_alignment|64 / 64|
|prefix_generated（特性 A）|True|
|max_tokens（一次性长回答）|160|
|hot / follow-up max_tokens|16|
|GPU|NVIDIA GeForce RTX 4070 Laptop GPU|

## 预注册门槛 / Pre-registered gates

- 紧预算 / tight budget = `1024`，宽松预算 / loose budget = `4096`。
- 收益门槛 / benefit gate: 相对 `E0 (LRU)`，紧预算下全部三个负载段合并后的总复用增幅 >= 5% 或总预填充降幅 >= 5%，且任一负载段不得出现超过 10% 的严重复用退化（防止 `hotspot_shift` 锁死）。 / Tight-budget aggregate gain across all three workload segments >= 5% in total reused tokens OR >= 5% reduction in total prefill tokens, AND no workload segment has a reused-token regression worse than 10%.
- 宽松预算守门 / loose guard: 总复用、总预填充、热点 TTFT 均值或 P95 任一项相对 `E0 (LRU)` 退化 >= 5% 即视为明显退化。 / No obvious degradation (>=5% worsening) at the loose budget.
- 所有负向增量（退化反例）均原样保留在 `summary.json` 与下方列表中。 / All negative deltas are retained as honest counterexamples.

## 1. 跨负载汇总 / Aggregate by budget and policy

|预算 Budget|策略 Policy|请求 n|复用 reused|预填充 prefill|热点 TTFT 均值|热点 TTFT P95|一次性长回答均值|一次性长回答 P95|均匀轮询均值|均匀轮询 P95|淘汰 evictions|回退 fallbacks|SHA256 与 LRU 一致率|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1024|E0 (LRU)|172|33,280|18,824|51.27|90.02|187.99|195.22|45.01|85.82|20|0|100.0%|
|1024|E1 (Freq)|172|25,600|26,504|65.86|109.07|190.17|194.47|65.43|98.24|50|0|100.0%|
|1024|E2 (Density)|172|25,600|26,504|65.31|84.00|186.76|194.73|55.89|123.07|50|0|100.0%|
|1024|E3 (Decay)|172|34,304|17,800|53.22|91.64|190.97|197.92|52.10|132.86|16|0|100.0%|
|4096|E0 (LRU)|172|36,352|15,752|46.94|90.92|195.59|203.80|52.40|145.60|0|0|100.0%|
|4096|E1 (Freq)|172|36,352|15,752|49.01|93.79|196.89|203.63|49.89|89.68|0|0|100.0%|
|4096|E2 (Density)|172|36,352|15,752|47.17|119.48|193.11|199.78|55.36|97.87|0|0|100.0%|
|4096|E3 (Decay)|172|36,352|15,752|47.78|94.31|198.75|207.05|53.02|104.31|0|0|100.0%|

## 2. 相对 LRU 的增量与门槛判定 / Deltas vs LRU and gate verdicts

|预算 Budget|策略 Policy|Δreused|Δprefill|Δhot mean|Δhot P95|Δoneshot mean|Δoneshot P95|Δevictions|复用降幅%|预填充降幅%|热点P95降幅%|收益门槛|无明显退化|本预算判定|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
|1024|E0 (LRU)|0.00|0.00|0.00|0.00|0.00|0.00|0.00|0.00|0.00|0.00|False|True|False|
|1024|E1 (Freq)|-7680.00|7680.00|14.59|19.05|2.17|-0.75|30.00|-23.08|-40.80|-21.16|False|False|False|
|1024|E2 (Density)|-7680.00|7680.00|14.04|-6.02|-1.23|-0.49|30.00|-23.08|-40.80|6.68|False|False|False|
|1024|E3 (Decay)|1024.00|-1024.00|1.95|1.62|2.98|2.70|-4.00|3.08|5.44|-1.80|True|True|True|
|4096|E0 (LRU)|0.00|0.00|0.00|0.00|0.00|0.00|0.00|0.00|0.00|0.00|False|True|False|
|4096|E1 (Freq)|0.00|0.00|2.07|2.87|1.30|-0.17|0.00|0.00|0.00|-3.16|False|True|False|
|4096|E2 (Density)|0.00|0.00|0.24|28.57|-2.49|-4.02|0.00|0.00|0.00|-31.42|False|False|False|
|4096|E3 (Decay)|0.00|0.00|0.84|3.40|3.15|3.25|0.00|0.00|0.00|-3.74|False|True|False|

说明：Δ = 候选 − E0(LRU)；降幅% = 相对 E0 的改善百分比，负值表示退化。 / Delta = candidate - LRU; reduction% is improvement vs LRU, negative means regression.

## 3. 分负载段结果 / Per-workload segment results

### hot_short_vs_oneshot_long — Hot Short vs One-Shot Long

3 repeated short hot sessions interleaved, plus periodic one-shot long-answer interfering sessions (requests/trial=52)

|预算 Budget|策略 Policy|复用 reused|预填充 prefill|热点均值|热点P95|一次性均值|一次性P95|均匀均值|均匀P95|淘汰 evictions|回退 fallbacks|SHA256=Lru|Δreused|Δprefill|ΔhotP95|退化项 regressions|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|1024|E0 (LRU)|7,680|8,928|57.49|119.08|187.99|195.22|n/a|n/a|16|0|100.0%|0.00|0.00|0.00|—|
|1024|E1 (Freq)|10,752|5,856|49.66|157.10|190.17|194.47|n/a|n/a|4|0|100.0%|3072.00|-3072.00|38.01|hot_ttft_ms_p95 -31.9%, oneshot_ttft_ms_mean -1.2%|
|1024|E2 (Density)|10,752|5,856|46.79|85.54|186.76|194.73|n/a|n/a|4|0|100.0%|3072.00|-3072.00|-33.54|—|
|1024|E3 (Decay)|10,752|5,856|56.64|92.52|190.97|197.92|n/a|n/a|4|0|100.0%|3072.00|-3072.00|-26.57|oneshot_ttft_ms_mean -1.6%, oneshot_ttft_ms_p95 -1.4%|
|4096|E0 (LRU)|10,752|5,856|48.79|135.66|195.59|203.80|n/a|n/a|0|0|100.0%|0.00|0.00|0.00|—|
|4096|E1 (Freq)|10,752|5,856|52.14|96.47|196.89|203.63|n/a|n/a|0|0|100.0%|0.00|0.00|-39.19|hot_ttft_ms_mean -6.9%, oneshot_ttft_ms_mean -0.7%|
|4096|E2 (Density)|10,752|5,856|49.40|138.64|193.11|199.78|n/a|n/a|0|0|100.0%|0.00|0.00|2.98|hot_ttft_ms_mean -1.2%, hot_ttft_ms_p95 -2.2%|
|4096|E3 (Decay)|10,752|5,856|50.76|94.31|198.75|207.05|n/a|n/a|0|0|100.0%|0.00|0.00|-41.34|hot_ttft_ms_mean -4.0%, oneshot_ttft_ms_mean -1.6%, oneshot_ttft_ms_p95 -1.6%|

### hotspot_shift — Hotspot Shift

hot group A for the first 4 rounds, then hot group B for 8 rounds; bounded-window adaptation and counterexamples are reported honestly (requests/trial=72)

|预算 Budget|策略 Policy|复用 reused|预填充 prefill|热点均值|热点P95|一次性均值|一次性P95|均匀均值|均匀P95|淘汰 evictions|回退 fallbacks|SHA256=Lru|Δreused|Δprefill|ΔhotP95|退化项 regressions|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|1024|E0 (LRU)|15,360|5,064|47.13|90.02|n/a|n/a|n/a|n/a|4|0|100.0%|0.00|0.00|0.00|—|
|1024|E1 (Freq)|4,608|15,816|76.66|90.73|n/a|n/a|n/a|n/a|46|0|100.0%|-10752.00|10752.00|0.71|reused_prompt_tokens -70.0%, prefill_tokens -212.3%, hot_ttft_ms_mean -62.6%, hot_ttft_ms_p95 -0.8%, prefix_evictions -1050.0%|
|1024|E2 (Density)|4,608|15,816|77.67|82.63|n/a|n/a|n/a|n/a|46|0|100.0%|-10752.00|10752.00|-7.38|reused_prompt_tokens -70.0%, prefill_tokens -212.3%, hot_ttft_ms_mean -64.8%, prefix_evictions -1050.0%|
|1024|E3 (Decay)|13,312|7,112|50.94|87.22|n/a|n/a|n/a|n/a|12|0|100.0%|-2048.00|2048.00|-2.80|reused_prompt_tokens -13.3%, prefill_tokens -40.4%, hot_ttft_ms_mean -8.1%, prefix_evictions -200.0%|
|4096|E0 (LRU)|15,360|5,064|45.70|90.92|n/a|n/a|n/a|n/a|0|0|100.0%|0.00|0.00|0.00|—|
|4096|E1 (Freq)|15,360|5,064|46.92|91.08|n/a|n/a|n/a|n/a|0|0|100.0%|0.00|0.00|0.17|hot_ttft_ms_mean -2.7%, hot_ttft_ms_p95 -0.2%|
|4096|E2 (Density)|15,360|5,064|45.69|98.56|n/a|n/a|n/a|n/a|0|0|100.0%|0.00|0.00|7.64|hot_ttft_ms_p95 -8.4%|
|4096|E3 (Decay)|15,360|5,064|45.79|94.77|n/a|n/a|n/a|n/a|0|0|100.0%|0.00|0.00|3.85|hot_ttft_ms_mean -0.2%, hot_ttft_ms_p95 -4.2%|

### uniform_round_robin — Uniform Round-Robin

4 similar short sessions rotated uniformly; checks for bias or degradation in an unbiased workload (requests/trial=48)

|预算 Budget|策略 Policy|复用 reused|预填充 prefill|热点均值|热点P95|一次性均值|一次性P95|均匀均值|均匀P95|淘汰 evictions|回退 fallbacks|SHA256=Lru|Δreused|Δprefill|ΔhotP95|退化项 regressions|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|1024|E0 (LRU)|10,240|4,832|n/a|n/a|n/a|n/a|45.01|85.82|0|0|100.0%|0.00|0.00|n/a|—|
|1024|E1 (Freq)|10,240|4,832|n/a|n/a|n/a|n/a|65.43|98.24|0|0|100.0%|0.00|0.00|n/a|uniform_ttft_ms_mean -45.4%, uniform_ttft_ms_p95 -14.5%|
|1024|E2 (Density)|10,240|4,832|n/a|n/a|n/a|n/a|55.89|123.07|0|0|100.0%|0.00|0.00|n/a|uniform_ttft_ms_mean -24.2%, uniform_ttft_ms_p95 -43.4%|
|1024|E3 (Decay)|10,240|4,832|n/a|n/a|n/a|n/a|52.10|132.86|0|0|100.0%|0.00|0.00|n/a|uniform_ttft_ms_mean -15.8%, uniform_ttft_ms_p95 -54.8%|
|4096|E0 (LRU)|10,240|4,832|n/a|n/a|n/a|n/a|52.40|145.60|0|0|100.0%|0.00|0.00|n/a|—|
|4096|E1 (Freq)|10,240|4,832|n/a|n/a|n/a|n/a|49.89|89.68|0|0|100.0%|0.00|0.00|n/a|—|
|4096|E2 (Density)|10,240|4,832|n/a|n/a|n/a|n/a|55.36|97.87|0|0|100.0%|0.00|0.00|n/a|uniform_ttft_ms_mean -5.6%|
|4096|E3 (Decay)|10,240|4,832|n/a|n/a|n/a|n/a|53.02|104.31|0|0|100.0%|0.00|0.00|n/a|uniform_ttft_ms_mean -1.2%|

## 4. 预注册结论 / Pre-registered verdicts

|策略 Policy|紧预算|合并复用降幅%|合并预填充降幅%|总收益>=5%|严重复用退化(>10%)|无严重复用退化|紧预算门槛|宽松预算|宽松预算无明显退化|宽松预算退化标记|预注册通过|
|---|---:|---:|---:|---|---|---|---:|---:|---|---|---|
|E1 (Freq)|1024|-23.1%|-40.8%|False|hotspot_shift=-70.0%|False|False|4096|True|none|False|
|E2 (Density)|1024|-23.1%|-40.8%|False|hotspot_shift=-70.0%|False|False|4096|False|hot_ttft_ms_p95=True|False|
|E3 (Decay)|1024|+3.1%|+5.4%|True|hotspot_shift=-13.3%|False|False|4096|True|none|False|

## 5. 退化反例清单 / Regression counterexamples (honest retention)

|范围 Scope|预算 Budget|策略 Policy|指标 Metric|降幅% Reduction|LRU 值|候选值|
|---|---:|---|---|---:|---:|---:|
|aggregate|1024|freq|reused_prompt_tokens|-23.08|33280.00|25600.00|
|aggregate|1024|freq|prefill_tokens|-40.80|18824.00|26504.00|
|aggregate|1024|freq|hot_ttft_ms_mean|-28.45|51.27|65.86|
|aggregate|1024|freq|hot_ttft_ms_p95|-21.16|90.02|109.07|
|aggregate|1024|freq|oneshot_ttft_ms_mean|-1.16|187.99|190.17|
|aggregate|1024|freq|uniform_ttft_ms_mean|-45.38|45.01|65.43|
|aggregate|1024|freq|uniform_ttft_ms_p95|-14.47|85.82|98.24|
|aggregate|1024|freq|prefix_evictions|-150.00|20.00|50.00|
|hot_short_vs_oneshot_long|1024|freq|hot_ttft_ms_p95|-31.92|119.08|157.10|
|hot_short_vs_oneshot_long|1024|freq|oneshot_ttft_ms_mean|-1.16|187.99|190.17|
|hotspot_shift|1024|freq|reused_prompt_tokens|-70.00|15360.00|4608.00|
|hotspot_shift|1024|freq|prefill_tokens|-212.32|5064.00|15816.00|
|hotspot_shift|1024|freq|hot_ttft_ms_mean|-62.65|47.13|76.66|
|hotspot_shift|1024|freq|hot_ttft_ms_p95|-0.79|90.02|90.73|
|hotspot_shift|1024|freq|prefix_evictions|-1050.00|4.00|46.00|
|uniform_round_robin|1024|freq|uniform_ttft_ms_mean|-45.38|45.01|65.43|
|uniform_round_robin|1024|freq|uniform_ttft_ms_p95|-14.47|85.82|98.24|
|aggregate|1024|density|reused_prompt_tokens|-23.08|33280.00|25600.00|
|aggregate|1024|density|prefill_tokens|-40.80|18824.00|26504.00|
|aggregate|1024|density|hot_ttft_ms_mean|-27.38|51.27|65.31|
|aggregate|1024|density|uniform_ttft_ms_mean|-24.19|45.01|55.89|
|aggregate|1024|density|uniform_ttft_ms_p95|-43.41|85.82|123.07|
|aggregate|1024|density|prefix_evictions|-150.00|20.00|50.00|
|hotspot_shift|1024|density|reused_prompt_tokens|-70.00|15360.00|4608.00|
|hotspot_shift|1024|density|prefill_tokens|-212.32|5064.00|15816.00|
|hotspot_shift|1024|density|hot_ttft_ms_mean|-64.79|47.13|77.67|
|hotspot_shift|1024|density|prefix_evictions|-1050.00|4.00|46.00|
|uniform_round_robin|1024|density|uniform_ttft_ms_mean|-24.19|45.01|55.89|
|uniform_round_robin|1024|density|uniform_ttft_ms_p95|-43.41|85.82|123.07|
|aggregate|1024|decay|hot_ttft_ms_mean|-3.79|51.27|53.22|
|aggregate|1024|decay|hot_ttft_ms_p95|-1.80|90.02|91.64|
|aggregate|1024|decay|oneshot_ttft_ms_mean|-1.59|187.99|190.97|
|aggregate|1024|decay|oneshot_ttft_ms_p95|-1.38|195.22|197.92|
|aggregate|1024|decay|uniform_ttft_ms_mean|-15.77|45.01|52.10|
|aggregate|1024|decay|uniform_ttft_ms_p95|-54.81|85.82|132.86|
|hot_short_vs_oneshot_long|1024|decay|oneshot_ttft_ms_mean|-1.59|187.99|190.97|
|hot_short_vs_oneshot_long|1024|decay|oneshot_ttft_ms_p95|-1.38|195.22|197.92|
|hotspot_shift|1024|decay|reused_prompt_tokens|-13.33|15360.00|13312.00|
|hotspot_shift|1024|decay|prefill_tokens|-40.44|5064.00|7112.00|
|hotspot_shift|1024|decay|hot_ttft_ms_mean|-8.07|47.13|50.94|
|hotspot_shift|1024|decay|prefix_evictions|-200.00|4.00|12.00|
|uniform_round_robin|1024|decay|uniform_ttft_ms_mean|-15.77|45.01|52.10|
|uniform_round_robin|1024|decay|uniform_ttft_ms_p95|-54.81|85.82|132.86|
|aggregate|4096|freq|hot_ttft_ms_mean|-4.41|46.94|49.01|
|aggregate|4096|freq|hot_ttft_ms_p95|-3.16|90.92|93.79|
|aggregate|4096|freq|oneshot_ttft_ms_mean|-0.66|195.59|196.89|
|hot_short_vs_oneshot_long|4096|freq|hot_ttft_ms_mean|-6.86|48.79|52.14|
|hot_short_vs_oneshot_long|4096|freq|oneshot_ttft_ms_mean|-0.66|195.59|196.89|
|hotspot_shift|4096|freq|hot_ttft_ms_mean|-2.67|45.70|46.92|
|hotspot_shift|4096|freq|hot_ttft_ms_p95|-0.18|90.92|91.08|
|aggregate|4096|density|hot_ttft_ms_mean|-0.51|46.94|47.17|
|aggregate|4096|density|hot_ttft_ms_p95|-31.42|90.92|119.48|
|aggregate|4096|density|uniform_ttft_ms_mean|-5.64|52.40|55.36|
|hot_short_vs_oneshot_long|4096|density|hot_ttft_ms_mean|-1.25|48.79|49.40|
|hot_short_vs_oneshot_long|4096|density|hot_ttft_ms_p95|-2.20|135.66|138.64|
|hotspot_shift|4096|density|hot_ttft_ms_p95|-8.41|90.92|98.56|
|uniform_round_robin|4096|density|uniform_ttft_ms_mean|-5.64|52.40|55.36|
|aggregate|4096|decay|hot_ttft_ms_mean|-1.79|46.94|47.78|
|aggregate|4096|decay|hot_ttft_ms_p95|-3.74|90.92|94.31|
|aggregate|4096|decay|oneshot_ttft_ms_mean|-1.61|195.59|198.75|
|aggregate|4096|decay|oneshot_ttft_ms_p95|-1.59|203.80|207.05|
|aggregate|4096|decay|uniform_ttft_ms_mean|-1.18|52.40|53.02|
|hot_short_vs_oneshot_long|4096|decay|hot_ttft_ms_mean|-4.04|48.79|50.76|
|hot_short_vs_oneshot_long|4096|decay|oneshot_ttft_ms_mean|-1.61|195.59|198.75|
|hot_short_vs_oneshot_long|4096|decay|oneshot_ttft_ms_p95|-1.59|203.80|207.05|
|hotspot_shift|4096|decay|hot_ttft_ms_mean|-0.19|45.70|45.79|
|hotspot_shift|4096|decay|hot_ttft_ms_p95|-4.23|90.92|94.77|
|uniform_round_robin|4096|decay|uniform_ttft_ms_mean|-1.18|52.40|53.02|

## 6. 校验与复现 / Validation and reproduction

- 固定历史生成 / Fixed-history generation: 15 sessions, 28 requests, prompt tokens=8792, output tokens=98。
- 每条回放请求校验 `ok==True`、`status==200`、`prefix_generated=true`、`reused_prompt_tokens < prompt`、`prefill_tokens == prompt - reused_prompt_tokens`、lookup/hit/reused 计数增量一致，且 `idle_prefix_tokens <= prefix_limit`。 / Per-request protocol and counter invariants are checked.
- `sha256_agreement_with_lru` 是每条请求输出文本 SHA256 与同一 trial 的 `E0 (LRU)` 对应请求完全一致的比例；贪心解码在缓存复用与重新预填充之间可能存在浮点归约差异，因此如实记录而不强行要求 100%。 / SHA256 agreement compares each request's output digest with the same-trial LRU request; greedy floating-point differences are reported honestly.
- 复算 / reproduce:

~~~bash
python3 tools/prefix_evict_bench.py --out build\prefix-evict-v2 --budgets 1024,4096 --trials 2 --max-tokens 160 --slots 2 --prefix-slots 6
~~~
