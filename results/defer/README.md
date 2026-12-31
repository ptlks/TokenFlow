# 有界前缀等待三组配对报告

[逐条交互对照](index.html) · [配对数据](paired.csv) · [统计汇总](summary.csv) · [运行条件](conditions.csv)

三组分别为按计划发送（`open`）、等同一会话上一条收完再发（`serial`），以及按计划发送并开启服务端 `TOKENFLOW_PREFIX_DEFER_MS=300` 与 `TOKENFLOW_PREFIX_DEFER_V2=1`（拥塞感知有界等待）的 `defer300`。

![三组追问首字 P95 与逐条 defer 提前量](prefix_defer.png)

## 1–4 轮追问首字 P95（从计划时刻计）

|轮次|`open`|`serial`|`defer300`|
|---|---:|---:|---:|
|第 1 轮|495.7 ms|417.9 ms|352.1 ms|
|第 2 轮|1383.3 ms|1012.3 ms|946.6 ms|
|第 3 轮|985.8 ms|701.8 ms|805.1 ms|
|第 4 轮|694.8 ms|806.9 ms|577.0 ms|
|全部|1308.5 ms|860.3 ms|805.1 ms|

## 全体达标数（计划时刻 500 ms 首字且 25 ms/token）

|轮次|`open`|`serial`|`defer300`|
|---|---:|---:|---:|
|第 1 轮|30/48|34/48|36/48|
|第 2 轮|0/48|11/48|11/48|
|第 3 轮|25/48|39/48|35/48|
|第 4 轮|27/48|37/48|32/48|
|全部|82/192|121/192|114/192|

## 第 4 轮 index=35/34/21 三组拆解

|index|session|turns|open 首字/reused/达标|serial 首字/reused/达标|defer 首字/reused/达标|defer 原因|defer_ms|overrun_ms|parent_hit|
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
|35|6|5|555.9 / 0 / 0|787.3 / 512 / 0|557.0 / 0 / 0|over_cap|0.0|0.0|0|
|34|9|5|575.8 / 0 / 0|806.9 / 320 / 0|577.0 / 0 / 0|over_cap|0.0|0.0|0|
|21|14|5|778.7 / 0 / 0|859.7 / 512 / 0|539.6 / 0 / 0|over_cap|0.0|0.0|0|

## 反例：defer 慢于对照的最差追问

- defer 慢于 open：第 3 轮 index=20，session=6，1110.1 ms 对 985.8 ms，慢 124.3 ms。
- defer 慢于 serial：第 3 轮 index=20，session=6，1110.1 ms 对 509.8 ms，慢 600.4 ms。

拥塞感知有界等待扩大了可等待的窗口，但并不总是更快：第 3 轮 `index=20` 慢于 `open` 124.3 ms、慢于 `serial` 600.4 ms。全体 192 条达标数中，`serial` 为 121/192，仍略高于 `defer300-v2` 的 114/192。

`planned_ttft_ms = lag_ms + ttft_ms`，含等待与发送偏移；`planned_met` 要求从计划时刻起首字不超过 500 ms 且每 token 时间不超过 25 ms。逐条数值见 `paired.csv`，运行条件与完整 defer 计数器见 `conditions.csv`。

## 复算和绘图

离线复算只需 Python 3.11+ 标准库；绘图另需 [Matplotlib](../../tools/requirements-plot.txt) 和中文字体。

~~~bash
python3 tools/prefix_defer_report.py results/defer build/prefix-defer-check --defer-ms 300
python3 tools/plot_prefix_defer.py results/defer build/prefix-defer-check --defer-ms 300 --pdf
~~~

按[运行说明](../../docs/usage.md)准备模型和服务后，可用 `python3 tools/width_load.py build/new-defer --prefix-defer-ms 300 --prefix-defer-v2` 按同一到达计划重新采集：

~~~bash
python3 tools/width_load.py build/new-defer --prefix-defer-ms 300 --prefix-defer-v2
python3 tools/prefix_defer_report.py build/new-defer build/new-defer-report --defer-ms 300 --verify-data
~~~
