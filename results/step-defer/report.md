# 特性 B 2×2 双因素基准报告 / Step-Defer 2x2 Benchmark Report

生成时间 / Generated: 2026-12-31 22:16:07 UTC

本报告与 `summary.json` 不包含任何提示词原文或模型输出原文；只保留长度、耗时、吞吐、复用/等待计数、SSE 事件字段和错误类型。

## 运行配置

|项 Item|值 Value|
|---|---|
|输出目录 out|`build/step-defer-2x2`|
|轮数 trials|3|
|slots|4|
|step_tokens|64|
|defer_ms|300|
|TPOT 达标阈值 T (ms)|35.000|
|prefix_tokens|4096|
|chunk_tokens|64|
|prefix_generated|False|
|policy / budget|fcfs / 8192|
|GPU|{'name': 'NVIDIA GeForce RTX 4070 Laptop GPU', 'driver_version': '617.42', 'memory.used': '0', 'temperature.gpu': '58'}|

### 四组 2×2 配置

|组 Arm|prefix_defer_ms|prefix_defer_v2|step_tokens|说明|
|---|---:|---|---:|---|
|B0|0|False|0|B0 (defer off, step off)|
|B1|300|True|0|B1 (defer on, step off)|
|B2|0|False|64|B2 (defer off, step on)|
|B3|300|True|64|B3 (defer on, step on)|

每个 (轮次, 负载分层, 组) 使用独立服务实例，固定 `TOKENFLOW_PREFIX_GENERATED=0`、FCFS、8192 KV 预算与 64-token 分块，避免跨组缓存/计数器残留。

### 确定性轮换顺序

|轮次 Trial|组顺序 Order|
|---|---|
|1|B0 → B2 → B1 → B3|
|2|B1 → B3 → B0 → B2|
|3|B2 → B3 → B1 → B0|

### 指标口径

- 背景流 SSE 间隔：`measure_chunks=True` 记录的非空文本增量时间戳相邻差值，取 P95/P99。
- 追问首字：追问客户端 `ttft_ms` 的 P50/P95。
- TPOT 达标吞吐：成功请求中 `tpot_ms <= T` 且可见输出 token 数 >=2 的可见输出 token 总量 / 整段墙钟时间；不足 2 个可见 token 的请求单独统计，不默认计入达标。
- 总输出吞吐：全部成功请求可见输出 token 总量 / 同一整段墙钟时间。
- `parent_hit`：统计 SSE 末帧 `prefix_defer_v1.parent_hit`；有追问请求时以追问请求数为分母，否则以实际收到的 defer 事件请求数为分母。
- 等待落空：服务端 `prefix_defer_timeout + prefix_defer_cancelled + prefix_defer_revised` 的本段增量。
- 联动交互效应：`(B3 - B2) - (B1 - B0)`；逐轮与汇总均给出。

## 负载分层：`mixed_overlap`

长背景解码流 + 同键重叠追问突发（长短混合前缀） / long background decode streams with same-key overlapping follow-ups using mixed long and short shared prefixes

### 汇总（全部轮次合并）

|组 Arm|配置|
|---|---|
|B0 (defer off, step off)|defer_ms=0, v2=False, step=0|
|B1 (defer on, step off)|defer_ms=300, v2=True, step=0|
|B2 (defer off, step on)|defer_ms=0, v2=False, step=64|
|B3 (defer on, step on)|defer_ms=300, v2=True, step=64|

#### 主指标与联动交互效应（汇总）

|指标 Metric|B0|B1|B2|B3|B3-B0|B3-B2|B1-B0|交互 (B3-B2)-(B1-B0)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|背景流非空 SSE 间隔 P95 (ms)|24.13|23.24|23.57|22.13|-2.01|-1.45|-0.89|-0.56|
|背景流非空 SSE 间隔 P99 (ms)|27.07|26.52|26.77|29.42|+2.35|+2.65|-0.55|+3.20|
|追问客户端首字 ttft P50 (ms)|117.51|123.05|115.33|115.19|-2.32|-0.15|+5.54|-5.69|
|追问客户端首字 ttft P95 (ms)|339.55|136.85|349.37|135.43|-204.12|-213.93|-202.70|-11.23|
|TPOT 达标吞吐 (token/s)|143.1267|156.4016|142.1195|156.5863|+13.4596|+14.4668|+13.2749|+1.1919|
|总输出吞吐 (token/s)|143.1267|156.4016|142.1195|156.5863|+13.4596|+14.4668|+13.2749|+1.1919|
|超时率 timeout_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|失败率 failure_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|实际复用 token 总量|0|6528|0|6528|+6528|+6528|+6528|0|
|父命中率 parent_hit|0.0000|1.0000|0.0000|1.0000|+1.0000|+1.0000|+1.0000|0.0000|
|等待落空 timeout/cancelled/revised|0|0|0|0|0|0|0|0|
|peak_step_tokens|128|128|64|64|-64|0|0|0|

#### 其他指标（汇总）

|指标 Metric|B0|B1|B2|B3|
|---|---:|---:|---:|---:|
|请求总数|30|30|30|30|
|成功请求数|30|30|30|30|
|失败请求数|0|0|0|0|
|超时请求数|0|0|0|0|
|TPOT 达标请求数|30|30|30|30|
|TPOT 达标可见 token 总量|2124|2124|2124|2124|
|不足 2 个可见 token 请求数|0|0|0|0|
|缺少 tpot_ms 请求数|0|0|0|0|
|超过 TPOT 阈值请求数|0|0|0|0|
|可见输出 token 总量|2124|2124|2124|2124|
|背景流请求数|6|6|6|6|
|背景流 SSE 间隔样本数|1734|1734|1734|1734|
|背景流 SSE 间隔 P50 (ms)|11.44|11.26|11.44|11.20|
|追问请求数|12|12|12|12|
|追问成功数|12|12|12|12|
|全部客户端首字 P50 (ms)|315.26|131.24|310.22|128.03|
|全部客户端首字 P95 (ms)|743.57|679.59|806.41|790.28|
|复用 token 均值/成功请求|0.00|217.60|0.00|217.60|
|defer 事件请求数|0|24|0|24|
|parent_hit 计数|0|12|0|12|
|parent_hit / defer 事件|n/a|0.5000|n/a|0.5000|
|prefix_deferred|0|12|0|12|
|prefix_defer_completed|0|12|0|12|
|prefix_defer_timeout|0|0|0|0|
|prefix_defer_cancelled|0|0|0|0|
|prefix_defer_revised|0|0|0|0|
|prefix_defer_over_cap|0|0|0|0|
|prefix_defer_low_gain|0|0|0|0|
|prefix_lookups|24|24|24|24|
|prefix_hits|0|12|0|12|
|prefix_evictions|18|6|18|6|
|prefix_fallbacks|0|0|0|0|
|整段墙钟时间 (ms)|14840.0|13580.4|14945.2|13564.4|

#### 等待、父命中与峰值步长（汇总）

|组 Arm|defer 事件|parent_hit|parent_hit_rate|deferred|completed|timeout|cancelled|revised|over_cap|low_gain|等待落空合计|peak_step_tokens|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|B0|0|0|0.0000|0|0|0|0|0|0|0|0|128|
|B1|24|12|1.0000|12|12|0|0|0|0|0|0|128|
|B2|0|0|0.0000|0|0|0|0|0|0|0|0|64|
|B3|24|12|1.0000|12|12|0|0|0|0|0|0|64|

#### 等待原因事件计数（SSE `prefix_defer_v1.reason`，汇总）

|组 Arm|completed|none|
|---|---:|---:|
|B0|0|0|
|B1|12|12|
|B2|0|0|
|B3|12|12|

#### 数据驱动观察（由汇总数值生成，不预设方向）

- 背景流非空 SSE 间隔 P95 (ms): B0=24.13, B1=23.24, B2=23.57, B3=22.13; B3-B2=-1.45（数值下降）, B1-B0=-0.89（数值下降）, 交互=(B3-B2)-(B1-B0)=-0.56（数值下降）; B3-B0=-2.01（数值下降）.
- 背景流非空 SSE 间隔 P99 (ms): B0=27.07, B1=26.52, B2=26.77, B3=29.42; B3-B2=+2.65（数值上升）, B1-B0=-0.55（数值下降）, 交互=(B3-B2)-(B1-B0)=+3.20（数值上升）; B3-B0=+2.35（数值上升）.
- 追问客户端首字 ttft P50 (ms): B0=117.51, B1=123.05, B2=115.33, B3=115.19; B3-B2=-0.15（数值下降）, B1-B0=+5.54（数值上升）, 交互=(B3-B2)-(B1-B0)=-5.69（数值下降）; B3-B0=-2.32（数值下降）.
- 追问客户端首字 ttft P95 (ms): B0=339.55, B1=136.85, B2=349.37, B3=135.43; B3-B2=-213.93（数值下降）, B1-B0=-202.70（数值下降）, 交互=(B3-B2)-(B1-B0)=-11.23（数值下降）; B3-B0=-204.12（数值下降）.
- TPOT 达标吞吐 (token/s): B0=143.1267, B1=156.4016, B2=142.1195, B3=156.5863; B3-B2=+14.4668（数值上升）, B1-B0=+13.2749（数值上升）, 交互=(B3-B2)-(B1-B0)=+1.1919（数值上升）; B3-B0=+13.4596（数值上升）.
- 总输出吞吐 (token/s): B0=143.1267, B1=156.4016, B2=142.1195, B3=156.5863; B3-B2=+14.4668（数值上升）, B1-B0=+13.2749（数值上升）, 交互=(B3-B2)-(B1-B0)=+1.1919（数值上升）; B3-B0=+13.4596（数值上升）.
- 超时率 timeout_rate: B0=0.000000, B1=0.000000, B2=0.000000, B3=0.000000; B3-B2=0.000000（持平）, B1-B0=0.000000（持平）, 交互=(B3-B2)-(B1-B0)=0.000000（持平）; B3-B0=0.000000（持平）.
- 失败率 failure_rate: B0=0.000000, B1=0.000000, B2=0.000000, B3=0.000000; B3-B2=0.000000（持平）, B1-B0=0.000000（持平）, 交互=(B3-B2)-(B1-B0)=0.000000（持平）; B3-B0=0.000000（持平）.
- 实际复用 token 总量: B0=0, B1=6528, B2=0, B3=6528; B3-B2=+6528（数值上升）, B1-B0=+6528（数值上升）, 交互=(B3-B2)-(B1-B0)=0（持平）; B3-B0=+6528（数值上升）.
- 父命中率 parent_hit: B0=0.0000, B1=1.0000, B2=0.0000, B3=1.0000; B3-B2=+1.0000（数值上升）, B1-B0=+1.0000（数值上升）, 交互=(B3-B2)-(B1-B0)=0.0000（持平）; B3-B0=+1.0000（数值上升）.
- 等待落空 timeout/cancelled/revised: B0=0, B1=0, B2=0, B3=0; B3-B2=0（持平）, B1-B0=0（持平）, 交互=(B3-B2)-(B1-B0)=0（持平）; B3-B0=0（持平）.
- peak_step_tokens: B0=128, B1=128, B2=64, B3=64; B3-B2=0（持平）, B1-B0=0（持平）, 交互=(B3-B2)-(B1-B0)=0（持平）; B3-B0=-64（数值下降）.

### 逐轮配对差值与交互效应

#### 第 1 轮 / Trial 1

|指标 Metric|B0|B1|B2|B3|B3-B0|B3-B2|B1-B0|交互 (B3-B2)-(B1-B0)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|背景流非空 SSE 间隔 P95 (ms)|24.10|23.51|23.73|22.85|-1.25|-0.88|-0.59|-0.29|
|背景流非空 SSE 间隔 P99 (ms)|25.19|26.73|26.77|27.12|+1.93|+0.35|+1.53|-1.18|
|追问客户端首字 ttft P50 (ms)|108.43|123.05|115.33|112.61|+4.18|-2.73|+14.63|-17.35|
|追问客户端首字 ttft P95 (ms)|339.55|136.85|349.37|130.76|-208.79|-218.60|-202.70|-15.90|
|TPOT 达标吞吐 (token/s)|141.8464|154.5158|140.3971|156.3220|+14.4756|+15.9249|+12.6694|+3.2555|
|总输出吞吐 (token/s)|141.8464|154.5158|140.3971|156.3220|+14.4756|+15.9249|+12.6694|+3.2555|
|超时率 timeout_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|失败率 failure_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|实际复用 token 总量|0|2176|0|2176|+2176|+2176|+2176|0|
|父命中率 parent_hit|0.0000|1.0000|0.0000|1.0000|+1.0000|+1.0000|+1.0000|0.0000|
|等待落空 timeout/cancelled/revised|0|0|0|0|0|0|0|0|
|peak_step_tokens|128|128|64|64|-64|0|0|0|

#### 第 2 轮 / Trial 2

|指标 Metric|B0|B1|B2|B3|B3-B0|B3-B2|B1-B0|交互 (B3-B2)-(B1-B0)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|背景流非空 SSE 间隔 P95 (ms)|23.63|23.39|23.81|22.79|-0.84|-1.01|-0.24|-0.78|
|背景流非空 SSE 间隔 P99 (ms)|25.96|26.28|27.47|25.97|+0.01|-1.50|+0.31|-1.81|
|追问客户端首字 ttft P50 (ms)|113.96|113.56|112.22|115.19|+1.23|+2.97|-0.39|+3.36|
|追问客户端首字 ttft P95 (ms)|335.44|131.28|330.02|135.43|-200.01|-194.59|-204.16|+9.57|
|TPOT 达标吞吐 (token/s)|146.3905|154.5990|143.1583|151.1997|+4.8092|+8.0414|+8.2085|-0.1671|
|总输出吞吐 (token/s)|146.3905|154.5990|143.1583|151.1997|+4.8092|+8.0414|+8.2085|-0.1671|
|超时率 timeout_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|失败率 failure_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|实际复用 token 总量|0|2176|0|2176|+2176|+2176|+2176|0|
|父命中率 parent_hit|0.0000|1.0000|0.0000|1.0000|+1.0000|+1.0000|+1.0000|0.0000|
|等待落空 timeout/cancelled/revised|0|0|0|0|0|0|0|0|
|peak_step_tokens|128|128|64|64|-64|0|0|0|

#### 第 3 轮 / Trial 3

|指标 Metric|B0|B1|B2|B3|B3-B0|B3-B2|B1-B0|交互 (B3-B2)-(B1-B0)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|背景流非空 SSE 间隔 P95 (ms)|25.14|22.86|23.24|21.18|-3.97|-2.06|-2.28|+0.22|
|背景流非空 SSE 间隔 P99 (ms)|28.84|26.23|26.90|29.90|+1.06|+3.00|-2.61|+5.61|
|追问客户端首字 ttft P50 (ms)|117.51|109.93|105.92|105.44|-12.06|-0.48|-7.58|+7.11|
|追问客户端首字 ttft P95 (ms)|329.31|131.24|349.19|122.49|-206.82|-226.70|-198.07|-28.63|
|TPOT 达标吞吐 (token/s)|141.2523|160.2254|142.8353|162.6560|+21.4037|+19.8207|+18.9731|+0.8476|
|总输出吞吐 (token/s)|141.2523|160.2254|142.8353|162.6560|+21.4037|+19.8207|+18.9731|+0.8476|
|超时率 timeout_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|失败率 failure_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|实际复用 token 总量|0|2176|0|2176|+2176|+2176|+2176|0|
|父命中率 parent_hit|0.0000|1.0000|0.0000|1.0000|+1.0000|+1.0000|+1.0000|0.0000|
|等待落空 timeout/cancelled/revised|0|0|0|0|0|0|0|0|
|peak_step_tokens|128|128|64|64|-64|0|0|0|

## 负载分层：`no_prefix_counterexample`

无共享前缀的低负载短提示并发反例 / low-load concurrent short prompts with no shared prefix

### 汇总（全部轮次合并）

|组 Arm|配置|
|---|---|
|B0 (defer off, step off)|defer_ms=0, v2=False, step=0|
|B1 (defer on, step off)|defer_ms=300, v2=True, step=0|
|B2 (defer off, step on)|defer_ms=0, v2=False, step=64|
|B3 (defer on, step on)|defer_ms=300, v2=True, step=64|

#### 主指标与联动交互效应（汇总）

|指标 Metric|B0|B1|B2|B3|B3-B0|B3-B2|B1-B0|交互 (B3-B2)-(B1-B0)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|背景流非空 SSE 间隔 P95 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|背景流非空 SSE 间隔 P99 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|追问客户端首字 ttft P50 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|追问客户端首字 ttft P95 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|TPOT 达标吞吐 (token/s)|85.8056|84.3169|79.5550|81.2546|-4.5510|+1.6996|-1.4887|+3.1883|
|总输出吞吐 (token/s)|85.8056|84.3169|79.5550|81.2546|-4.5510|+1.6996|-1.4887|+3.1883|
|超时率 timeout_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|失败率 failure_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|实际复用 token 总量|0|0|0|0|0|0|0|0|
|父命中率 parent_hit|n/a|0.0000|n/a|0.0000|n/a|n/a|n/a|n/a|
|等待落空 timeout/cancelled/revised|0|0|0|0|0|0|0|0|
|peak_step_tokens|115|115|64|64|-51|0|0|0|

#### 其他指标（汇总）

|指标 Metric|B0|B1|B2|B3|
|---|---:|---:|---:|---:|
|请求总数|18|18|18|18|
|成功请求数|18|18|18|18|
|失败请求数|0|0|0|0|
|超时请求数|0|0|0|0|
|TPOT 达标请求数|18|18|18|18|
|TPOT 达标可见 token 总量|432|432|432|432|
|不足 2 个可见 token 请求数|0|0|0|0|
|缺少 tpot_ms 请求数|0|0|0|0|
|超过 TPOT 阈值请求数|0|0|0|0|
|可见输出 token 总量|432|432|432|432|
|背景流请求数|0|0|0|0|
|背景流 SSE 间隔样本数|0|0|0|0|
|背景流 SSE 间隔 P50 (ms)|n/a|n/a|n/a|n/a|
|追问请求数|0|0|0|0|
|追问成功数|0|0|0|0|
|全部客户端首字 P50 (ms)|68.83|67.16|80.38|79.08|
|全部客户端首字 P95 (ms)|672.24|657.20|812.09|765.69|
|复用 token 均值/成功请求|0.00|0.00|0.00|0.00|
|defer 事件请求数|0|18|0|18|
|parent_hit 计数|0|0|0|0|
|parent_hit / defer 事件|n/a|0.0000|n/a|0.0000|
|prefix_deferred|0|0|0|0|
|prefix_defer_completed|0|0|0|0|
|prefix_defer_timeout|0|0|0|0|
|prefix_defer_cancelled|0|0|0|0|
|prefix_defer_revised|0|0|0|0|
|prefix_defer_over_cap|0|0|0|0|
|prefix_defer_low_gain|0|0|0|0|
|prefix_lookups|18|18|18|18|
|prefix_hits|0|0|0|0|
|prefix_evictions|6|6|6|6|
|prefix_fallbacks|0|0|0|0|
|整段墙钟时间 (ms)|5034.6|5123.5|5430.2|5316.6|

#### 等待、父命中与峰值步长（汇总）

|组 Arm|defer 事件|parent_hit|parent_hit_rate|deferred|completed|timeout|cancelled|revised|over_cap|low_gain|等待落空合计|peak_step_tokens|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|B0|0|0|n/a|0|0|0|0|0|0|0|0|115|
|B1|18|0|0.0000|0|0|0|0|0|0|0|0|115|
|B2|0|0|n/a|0|0|0|0|0|0|0|0|64|
|B3|18|0|0.0000|0|0|0|0|0|0|0|0|64|

#### 等待原因事件计数（SSE `prefix_defer_v1.reason`，汇总）

|组 Arm|none|
|---|---:|
|B0|0|
|B1|18|
|B2|0|
|B3|18|

#### 数据驱动观察（由汇总数值生成，不预设方向）

- 背景流非空 SSE 间隔 P95 (ms): B0=n/a, B1=n/a, B2=n/a, B3=n/a; B3-B2=n/a（无数据）, B1-B0=n/a（无数据）, 交互=(B3-B2)-(B1-B0)=n/a（无数据）; B3-B0=n/a（无数据）.
- 背景流非空 SSE 间隔 P99 (ms): B0=n/a, B1=n/a, B2=n/a, B3=n/a; B3-B2=n/a（无数据）, B1-B0=n/a（无数据）, 交互=(B3-B2)-(B1-B0)=n/a（无数据）; B3-B0=n/a（无数据）.
- 追问客户端首字 ttft P50 (ms): B0=n/a, B1=n/a, B2=n/a, B3=n/a; B3-B2=n/a（无数据）, B1-B0=n/a（无数据）, 交互=(B3-B2)-(B1-B0)=n/a（无数据）; B3-B0=n/a（无数据）.
- 追问客户端首字 ttft P95 (ms): B0=n/a, B1=n/a, B2=n/a, B3=n/a; B3-B2=n/a（无数据）, B1-B0=n/a（无数据）, 交互=(B3-B2)-(B1-B0)=n/a（无数据）; B3-B0=n/a（无数据）.
- TPOT 达标吞吐 (token/s): B0=85.8056, B1=84.3169, B2=79.5550, B3=81.2546; B3-B2=+1.6996（数值上升）, B1-B0=-1.4887（数值下降）, 交互=(B3-B2)-(B1-B0)=+3.1883（数值上升）; B3-B0=-4.5510（数值下降）.
- 总输出吞吐 (token/s): B0=85.8056, B1=84.3169, B2=79.5550, B3=81.2546; B3-B2=+1.6996（数值上升）, B1-B0=-1.4887（数值下降）, 交互=(B3-B2)-(B1-B0)=+3.1883（数值上升）; B3-B0=-4.5510（数值下降）.
- 超时率 timeout_rate: B0=0.000000, B1=0.000000, B2=0.000000, B3=0.000000; B3-B2=0.000000（持平）, B1-B0=0.000000（持平）, 交互=(B3-B2)-(B1-B0)=0.000000（持平）; B3-B0=0.000000（持平）.
- 失败率 failure_rate: B0=0.000000, B1=0.000000, B2=0.000000, B3=0.000000; B3-B2=0.000000（持平）, B1-B0=0.000000（持平）, 交互=(B3-B2)-(B1-B0)=0.000000（持平）; B3-B0=0.000000（持平）.
- 实际复用 token 总量: B0=0, B1=0, B2=0, B3=0; B3-B2=0（持平）, B1-B0=0（持平）, 交互=(B3-B2)-(B1-B0)=0（持平）; B3-B0=0（持平）.
- 父命中率 parent_hit: B0=n/a, B1=0.0000, B2=n/a, B3=0.0000; B3-B2=n/a（无数据）, B1-B0=n/a（无数据）, 交互=(B3-B2)-(B1-B0)=n/a（无数据）; B3-B0=n/a（无数据）.
- 等待落空 timeout/cancelled/revised: B0=0, B1=0, B2=0, B3=0; B3-B2=0（持平）, B1-B0=0（持平）, 交互=(B3-B2)-(B1-B0)=0（持平）; B3-B0=0（持平）.
- peak_step_tokens: B0=115, B1=115, B2=64, B3=64; B3-B2=0（持平）, B1-B0=0（持平）, 交互=(B3-B2)-(B1-B0)=0（持平）; B3-B0=-51（数值下降）.

### 逐轮配对差值与交互效应

#### 第 1 轮 / Trial 1

|指标 Metric|B0|B1|B2|B3|B3-B0|B3-B2|B1-B0|交互 (B3-B2)-(B1-B0)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|背景流非空 SSE 间隔 P95 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|背景流非空 SSE 间隔 P99 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|追问客户端首字 ttft P50 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|追问客户端首字 ttft P95 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|TPOT 达标吞吐 (token/s)|89.1598|80.1021|80.4100|76.5940|-12.5658|-3.8160|-9.0577|+5.2417|
|总输出吞吐 (token/s)|89.1598|80.1021|80.4100|76.5940|-12.5658|-3.8160|-9.0577|+5.2417|
|超时率 timeout_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|失败率 failure_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|实际复用 token 总量|0|0|0|0|0|0|0|0|
|父命中率 parent_hit|n/a|0.0000|n/a|0.0000|n/a|n/a|n/a|n/a|
|等待落空 timeout/cancelled/revised|0|0|0|0|0|0|0|0|
|peak_step_tokens|115|115|64|64|-51|0|0|0|

#### 第 2 轮 / Trial 2

|指标 Metric|B0|B1|B2|B3|B3-B0|B3-B2|B1-B0|交互 (B3-B2)-(B1-B0)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|背景流非空 SSE 间隔 P95 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|背景流非空 SSE 间隔 P99 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|追问客户端首字 ttft P50 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|追问客户端首字 ttft P95 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|TPOT 达标吞吐 (token/s)|85.7247|86.9494|78.3818|87.0060|+1.2813|+8.6242|+1.2247|+7.3995|
|总输出吞吐 (token/s)|85.7247|86.9494|78.3818|87.0060|+1.2813|+8.6242|+1.2247|+7.3995|
|超时率 timeout_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|失败率 failure_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|实际复用 token 总量|0|0|0|0|0|0|0|0|
|父命中率 parent_hit|n/a|0.0000|n/a|0.0000|n/a|n/a|n/a|n/a|
|等待落空 timeout/cancelled/revised|0|0|0|0|0|0|0|0|
|peak_step_tokens|115|115|64|64|-51|0|0|0|

#### 第 3 轮 / Trial 3

|指标 Metric|B0|B1|B2|B3|B3-B0|B3-B2|B1-B0|交互 (B3-B2)-(B1-B0)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|背景流非空 SSE 间隔 P95 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|背景流非空 SSE 间隔 P99 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|追问客户端首字 ttft P50 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|追问客户端首字 ttft P95 (ms)|n/a|n/a|n/a|n/a|n/a|n/a|n/a|n/a|
|TPOT 达标吞吐 (token/s)|82.7698|86.2437|79.9014|80.8298|-1.9400|+0.9284|+3.4739|-2.5455|
|总输出吞吐 (token/s)|82.7698|86.2437|79.9014|80.8298|-1.9400|+0.9284|+3.4739|-2.5455|
|超时率 timeout_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|失败率 failure_rate|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|0.000000|
|实际复用 token 总量|0|0|0|0|0|0|0|0|
|父命中率 parent_hit|n/a|0.0000|n/a|0.0000|n/a|n/a|n/a|n/a|
|等待落空 timeout/cancelled/revised|0|0|0|0|0|0|0|0|
|peak_step_tokens|115|115|64|64|-51|0|0|0|

## 反例清单（全部保留）

- 设计内反例负载：`no_prefix_counterexample`；逐轮逐组结果与原始逐请求数值均保留在 `summary.json`，上方同名章节已完整列出该负载。

### 指标负向变化（按指标方向与容差由数据判定）

|类型|分层|范围|轮次|对比|指标|基线值|处理值|差值|指标方向|
|---|---|---|---:|---|---|---:|---:|---:|---|
|metric_regression|mixed_overlap|aggregate|n/a|B1 - B0|追问客户端首字 ttft P50 (ms)|117.51|123.05|+5.54|lower_is_better|
|metric_regression|mixed_overlap|aggregate|n/a|B2 - B0|追问客户端首字 ttft P95 (ms)|339.55|349.37|+9.82|lower_is_better|
|metric_regression|mixed_overlap|aggregate|n/a|B2 - B0|全部客户端首字 P95 (ms)|743.57|806.41|+62.84|lower_is_better|
|metric_regression|mixed_overlap|aggregate|n/a|B2 - B0|TPOT 达标吞吐 (token/s)|143.1267|142.1195|-1.0072|higher_is_better|
|metric_regression|mixed_overlap|aggregate|n/a|B2 - B0|总输出吞吐 (token/s)|143.1267|142.1195|-1.0072|higher_is_better|
|metric_regression|mixed_overlap|aggregate|n/a|B3 - B0|背景流非空 SSE 间隔 P99 (ms)|27.07|29.42|+2.35|lower_is_better|
|metric_regression|mixed_overlap|aggregate|n/a|B3 - B0|全部客户端首字 P95 (ms)|743.57|790.28|+46.71|lower_is_better|
|interaction_regression|mixed_overlap|aggregate|n/a|(B3 - B2) - (B1 - B0)|背景流非空 SSE 间隔 P99 (ms)|0.00|3.20|+3.20|lower_is_better|
|metric_regression|mixed_overlap|trial|1|B1 - B0|背景流非空 SSE 间隔 P99 (ms)|25.19|26.73|+1.53|lower_is_better|
|metric_regression|mixed_overlap|trial|1|B1 - B0|追问客户端首字 ttft P50 (ms)|108.43|123.05|+14.63|lower_is_better|
|metric_regression|mixed_overlap|trial|1|B2 - B0|背景流非空 SSE 间隔 P99 (ms)|25.19|26.77|+1.58|lower_is_better|
|metric_regression|mixed_overlap|trial|1|B2 - B0|追问客户端首字 ttft P50 (ms)|108.43|115.33|+6.91|lower_is_better|
|metric_regression|mixed_overlap|trial|1|B2 - B0|追问客户端首字 ttft P95 (ms)|339.55|349.37|+9.82|lower_is_better|
|metric_regression|mixed_overlap|trial|1|B2 - B0|全部客户端首字 P50 (ms)|303.21|309.70|+6.50|lower_is_better|
|metric_regression|mixed_overlap|trial|1|B2 - B0|全部客户端首字 P95 (ms)|786.93|823.02|+36.09|lower_is_better|
|metric_regression|mixed_overlap|trial|1|B2 - B0|TPOT 达标吞吐 (token/s)|141.8464|140.3971|-1.4493|higher_is_better|
|metric_regression|mixed_overlap|trial|1|B2 - B0|总输出吞吐 (token/s)|141.8464|140.3971|-1.4493|higher_is_better|
|metric_regression|mixed_overlap|trial|1|B3 - B0|背景流非空 SSE 间隔 P99 (ms)|25.19|27.12|+1.93|lower_is_better|
|metric_regression|mixed_overlap|trial|1|B3 - B0|追问客户端首字 ttft P50 (ms)|108.43|112.61|+4.18|lower_is_better|
|metric_regression|mixed_overlap|trial|2|B1 - B0|背景流非空 SSE 间隔 P99 (ms)|25.96|26.28|+0.31|lower_is_better|
|metric_regression|mixed_overlap|trial|2|B1 - B0|全部客户端首字 P95 (ms)|686.33|725.39|+39.06|lower_is_better|
|metric_regression|mixed_overlap|trial|2|B2 - B0|背景流非空 SSE 间隔 P95 (ms)|23.63|23.81|+0.18|lower_is_better|
|metric_regression|mixed_overlap|trial|2|B2 - B0|背景流非空 SSE 间隔 P99 (ms)|25.96|27.47|+1.51|lower_is_better|
|metric_regression|mixed_overlap|trial|2|B2 - B0|全部客户端首字 P50 (ms)|306.08|315.41|+9.32|lower_is_better|
|metric_regression|mixed_overlap|trial|2|B2 - B0|全部客户端首字 P95 (ms)|686.33|746.13|+59.80|lower_is_better|
|metric_regression|mixed_overlap|trial|2|B2 - B0|TPOT 达标吞吐 (token/s)|146.3905|143.1583|-3.2322|higher_is_better|
|metric_regression|mixed_overlap|trial|2|B2 - B0|总输出吞吐 (token/s)|146.3905|143.1583|-3.2322|higher_is_better|
|metric_regression|mixed_overlap|trial|2|B3 - B0|背景流非空 SSE 间隔 P99 (ms)|25.96|25.97|+0.01|lower_is_better|
|metric_regression|mixed_overlap|trial|2|B3 - B0|追问客户端首字 ttft P50 (ms)|113.96|115.19|+1.23|lower_is_better|
|metric_regression|mixed_overlap|trial|2|B3 - B0|全部客户端首字 P95 (ms)|686.33|807.01|+120.67|lower_is_better|
|interaction_regression|mixed_overlap|trial|2|(B3 - B2) - (B1 - B0)|追问客户端首字 ttft P50 (ms)|0.00|3.36|+3.36|lower_is_better|
|interaction_regression|mixed_overlap|trial|2|(B3 - B2) - (B1 - B0)|追问客户端首字 ttft P95 (ms)|0.00|9.57|+9.57|lower_is_better|
|interaction_regression|mixed_overlap|trial|2|(B3 - B2) - (B1 - B0)|TPOT 达标吞吐 (token/s)|0.0000|-0.1671|-0.1671|higher_is_better|
|interaction_regression|mixed_overlap|trial|2|(B3 - B2) - (B1 - B0)|总输出吞吐 (token/s)|0.0000|-0.1671|-0.1671|higher_is_better|
|metric_regression|mixed_overlap|trial|3|B2 - B0|追问客户端首字 ttft P95 (ms)|329.31|349.19|+19.89|lower_is_better|
|metric_regression|mixed_overlap|trial|3|B2 - B0|全部客户端首字 P95 (ms)|731.10|801.15|+70.05|lower_is_better|
|metric_regression|mixed_overlap|trial|3|B3 - B0|背景流非空 SSE 间隔 P99 (ms)|28.84|29.90|+1.06|lower_is_better|
|interaction_regression|mixed_overlap|trial|3|(B3 - B2) - (B1 - B0)|背景流非空 SSE 间隔 P95 (ms)|0.00|0.22|+0.22|lower_is_better|
|interaction_regression|mixed_overlap|trial|3|(B3 - B2) - (B1 - B0)|背景流非空 SSE 间隔 P99 (ms)|0.00|5.61|+5.61|lower_is_better|
|interaction_regression|mixed_overlap|trial|3|(B3 - B2) - (B1 - B0)|追问客户端首字 ttft P50 (ms)|0.00|7.11|+7.11|lower_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B1 - B0|TPOT 达标吞吐 (token/s)|85.8056|84.3169|-1.4887|higher_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B1 - B0|总输出吞吐 (token/s)|85.8056|84.3169|-1.4887|higher_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B2 - B0|全部客户端首字 P50 (ms)|68.83|80.38|+11.55|lower_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B2 - B0|全部客户端首字 P95 (ms)|672.24|812.09|+139.85|lower_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B2 - B0|TPOT 达标吞吐 (token/s)|85.8056|79.5550|-6.2506|higher_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B2 - B0|总输出吞吐 (token/s)|85.8056|79.5550|-6.2506|higher_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B3 - B0|全部客户端首字 P50 (ms)|68.83|79.08|+10.25|lower_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B3 - B0|全部客户端首字 P95 (ms)|672.24|765.69|+93.44|lower_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B3 - B0|TPOT 达标吞吐 (token/s)|85.8056|81.2546|-4.5510|higher_is_better|
|metric_regression|no_prefix_counterexample|aggregate|n/a|B3 - B0|总输出吞吐 (token/s)|85.8056|81.2546|-4.5510|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B1 - B0|全部客户端首字 P50 (ms)|68.83|74.82|+5.99|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B1 - B0|全部客户端首字 P95 (ms)|491.20|657.20|+165.99|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B1 - B0|TPOT 达标吞吐 (token/s)|89.1598|80.1021|-9.0577|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B1 - B0|总输出吞吐 (token/s)|89.1598|80.1021|-9.0577|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B2 - B0|全部客户端首字 P50 (ms)|68.83|80.14|+11.31|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B2 - B0|全部客户端首字 P95 (ms)|491.20|652.82|+161.62|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B2 - B0|TPOT 达标吞吐 (token/s)|89.1598|80.4100|-8.7498|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B2 - B0|总输出吞吐 (token/s)|89.1598|80.4100|-8.7498|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B3 - B0|全部客户端首字 P50 (ms)|68.83|87.80|+18.97|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B3 - B0|全部客户端首字 P95 (ms)|491.20|727.22|+236.02|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B3 - B0|TPOT 达标吞吐 (token/s)|89.1598|76.5940|-12.5658|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|1|B3 - B0|总输出吞吐 (token/s)|89.1598|76.5940|-12.5658|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|2|B1 - B0|全部客户端首字 P50 (ms)|63.20|65.46|+2.26|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|2|B2 - B0|全部客户端首字 P50 (ms)|63.20|83.81|+20.60|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|2|B2 - B0|全部客户端首字 P95 (ms)|672.24|715.81|+43.56|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|2|B2 - B0|TPOT 达标吞吐 (token/s)|85.7247|78.3818|-7.3429|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|2|B2 - B0|总输出吞吐 (token/s)|85.7247|78.3818|-7.3429|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|2|B3 - B0|全部客户端首字 P50 (ms)|63.20|78.86|+15.66|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|3|B2 - B0|全部客户端首字 P50 (ms)|67.08|71.72|+4.64|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|3|B2 - B0|全部客户端首字 P95 (ms)|628.30|812.09|+183.79|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|3|B2 - B0|TPOT 达标吞吐 (token/s)|82.7698|79.9014|-2.8684|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|3|B2 - B0|总输出吞吐 (token/s)|82.7698|79.9014|-2.8684|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|3|B3 - B0|全部客户端首字 P50 (ms)|67.08|75.63|+8.55|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|3|B3 - B0|全部客户端首字 P95 (ms)|628.30|765.69|+137.39|lower_is_better|
|metric_regression|no_prefix_counterexample|trial|3|B3 - B0|TPOT 达标吞吐 (token/s)|82.7698|80.8298|-1.9400|higher_is_better|
|metric_regression|no_prefix_counterexample|trial|3|B3 - B0|总输出吞吐 (token/s)|82.7698|80.8298|-1.9400|higher_is_better|
|interaction_regression|no_prefix_counterexample|trial|3|(B3 - B2) - (B1 - B0)|TPOT 达标吞吐 (token/s)|0.0000|-2.5455|-2.5455|higher_is_better|
|interaction_regression|no_prefix_counterexample|trial|3|(B3 - B2) - (B1 - B0)|总输出吞吐 (token/s)|0.0000|-2.5455|-2.5455|higher_is_better|

### 等待落空（timeout / cancelled / revised）

- 本次数据未记录到 timeout/cancelled/revised 等待落空。

### 超时与失败请求

- 本次数据未记录到超时或失败请求。

## 复算与说明

复算命令：

~~~bash
python3 tools/step_defer_bench.py --out build/step-defer-2x2 --trials 3 --slots 4 --step-tokens 64 --defer-ms 300 --tpot-target-ms 35.0 --prefix-tokens 4096
~~~

- 离线合成数据冒烟与 `py_compile` 不启动 GPU 服务；真实运行按 `docs/usage.md` 准备模型与 `build/tokenflow`。
- 详细逐请求数值、SSE 间隔数组、事件字段与全部反例条目见 `summary.json`；其中不含提示词或模型回复原文。
